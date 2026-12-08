# -*- coding: utf-8 -*-
"""模型定位与逐日推理（口径与 src/train/verify.py 完全一致）。

推理参数 sources：
    1. 模型同目录的 <模型名>.valid.json（训练时保存的清单，含 items / seq_len /
       label / classes / batch_tfms）—— 优先；
    2. 清单缺失时回退 config/classify_train.json 的 slice 段；
       classes 从 learn.dls.vocab 读取。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.train.data import DEFAULT_CONFIG as TRAIN_CONFIG
from src.train.data import load_config as load_train_config
from src.train.verify import predict_last_rows

MANIFEST_SUFFIX = ".valid.json"


def find_latest_model(models_dir: Path) -> Path:
    """在 models 目录（含子目录）中取最新修改的 .pkl。"""
    models_dir = Path(models_dir)
    candidates = [p for p in models_dir.rglob("*.pkl") if p.is_file()]
    if not candidates:
        raise FileNotFoundError(f"models 目录下未找到 .pkl 模型: {models_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def load_manifest(model_path: Path) -> dict | None:
    """读取模型同目录的 <模型名>.valid.json；不存在时返回 None。"""
    manifest = Path(model_path).with_suffix(MANIFEST_SUFFIX)
    if not manifest.exists():
        return None
    try:
        with open(manifest, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # noqa: BLE001
        logging.warning("读取模型清单失败 %s: %s", manifest, exc)
        return None


# 模型 pkl 未保存类别顺序（tsai 导出后 dls.vocab 为空），清单缺失时的兜底
# 类别顺序，与 src/prediction/predict.py 保持一致（训练时 vocab = sorted(set(y))）。
DEFAULT_CLASSES = ("B", "N", "T")


def resolve_params(manifest: dict | None,
                   train_cfg_path: Path = TRAIN_CONFIG) -> dict:
    """确定推理参数：items / seq_len / label / classes / batch_tfms。

    清单（<模型名>.valid.json）优先；清单缺失时回退训练配置的 slice 参数，
    类别顺序按 DEFAULT_CLASSES 兜底（与 prediction.py 同口径）。
    """
    if manifest and manifest.get("items") and manifest.get("seq_len"):
        classes = [str(c) for c in (manifest.get("classes") or DEFAULT_CLASSES)]
        return {
            "items": [str(c) for c in manifest["items"]],
            "seq_len": int(manifest["seq_len"]),
            "label": str(manifest.get("label") or "峰值标签"),
            "classes": classes,
            "batch_tfms": manifest.get("batch_tfms", ""),
            "source": "manifest",
        }

    cfg = load_train_config(train_cfg_path)
    logging.warning("模型清单缺失，回退 %s 的 slice 参数推理（类别顺序按 %s）",
                    Path(train_cfg_path).name, list(DEFAULT_CLASSES))
    return {
        "items": list(cfg["items"]),
        "seq_len": int(cfg["seq_len"]),
        "label": str(cfg["label"]),
        "classes": list(DEFAULT_CLASSES),
        "batch_tfms": cfg.get("batch_tfms", ""),
        "source": "train_config",
    }


def label_conf(probas: list[float] | None, label: str,
               classes: list[str]) -> float | None:
    """被预测类别的置信度（probas 列序 = classes）；不可用时返回 None。"""
    if not probas or not classes:
        return None
    try:
        idx = classes.index(label)
    except ValueError:
        return None
    if not 0 <= idx < len(probas):
        return None
    v = float(probas[idx])
    return round(v, 4) if np.isfinite(v) else None


def setup_torch_device(learn) -> str:
    """把模型放到可用设备：优先 Apple MPS（实测快 30+ 倍），否则 CPU。

    可用环境变量 PAPER_DEVICE=cpu 强制使用 CPU（用于对齐 / 排查）。
    """
    try:
        import os

        import torch
        want = str(os.environ.get("PAPER_DEVICE", "auto")).strip().lower()
        if want in ("auto", "mps") and torch.backends.mps.is_available():
            learn.model.to("mps")
            return "mps"
    except Exception as exc:  # noqa: BLE001
        logging.warning("MPS 初始化失败，回退 CPU: %s", exc)
    return "cpu"


def setup_torch_threads(max_threads: int = 8) -> int:
    """设置 torch CPU 线程数。

    单进程用多线程（默认 8）最快（200 交易日 / 959 只约 6 分钟）；
    多进程并行时每个进程必须限 1 线程，否则线程争用 + 热节流会慢数倍
    （见 scripts/paper_trading_sweep.py 的 --threads）。可用环境变量
    PAPER_TORCH_THREADS 覆盖。
    """
    try:
        import os

        import torch
        want = int(os.environ.get("PAPER_TORCH_THREADS", max_threads))
        n = max(1, min(want, os.cpu_count() or 1))
        torch.set_num_threads(n)
        return n
    except Exception:  # noqa: BLE001
        return 1


class Predictor:
    """逐日推理封装：用前 seq_len 天（含当日）预测当日标签。"""

    def __init__(self, model_path: Path, params: dict):
        self.model_path = Path(model_path)
        self.params = params
        self._learn = None
        self._classes = [str(c) for c in (params.get("classes") or [])]

    @property
    def classes(self) -> list[str]:
        return list(self._classes)

    def _ensure_loaded(self) -> None:
        if self._learn is not None:
            return
        from tsai.inference import load_learner
        n = setup_torch_threads()
        self._learn = load_learner(self.model_path)
        device = setup_torch_device(self._learn)
        logging.info("推理设备: %s（CPU 线程数 %d）", device, n)
        if not self._classes:
            # pkl 内通常不含类别顺序（verify 从清单读取，见 src/prediction/predict.py）
            self._classes = list(DEFAULT_CLASSES)

    def predict_rows(self, df: pd.DataFrame,
                     positions: list[int]) -> dict[int, tuple[str, float | None]]:
        """对 df 中给定行索引逐日推理，返回 {行索引: (标签, 置信度)}。"""
        self._ensure_loaded()
        items = self.params["items"]
        missing = [c for c in items if c not in df.columns]
        if missing:
            raise ValueError(f"推理特征缺失: {missing}")
        preds = predict_last_rows(
            self._learn, df, items, int(self.params["seq_len"]), positions,
            batch_tfms=self.params.get("batch_tfms"),
            classes=self._classes)
        out: dict[int, tuple[str, float | None]] = {}
        for idx, (label, probas) in preds.items():
            out[int(idx)] = (str(label), label_conf(probas, str(label), self._classes))
        return out


def predict_frame(predictor: Predictor, df: pd.DataFrame,
                  start_pos: int, end_pos: int) -> dict[int, tuple[str, float | None]]:
    """对 df 的 [start_pos, end_pos] 行区间逐日推理（两端闭区间）。"""
    if end_pos < start_pos:
        return {}
    positions = list(range(max(0, start_pos), min(len(df) - 1, end_pos) + 1))
    return predictor.predict_rows(df, positions)
