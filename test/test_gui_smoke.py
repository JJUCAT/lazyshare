# -*- coding: utf-8 -*-
"""GUI 冒烟测试（离屏渲染）：主窗口构建、加载、渲染、峰值标签、最近文件、窗口显示配置。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.gui.business.chart_model import ChartModel
from src.gui.business.data_store import DataStore
from src.gui.business.recent_files import RecentFiles
from src.gui.business.window_config import WindowConfig
from src.gui.ui.dialogs import AddDataDialog, DeleteDataDialog
from src.gui.ui.main_window import MainWindow
from src.gui.ui.sub_win import label_stack_tops

from test.test_gui_business import make_sample_csv


def color_pixel_count(img, hex_color: str, tol: int = 30) -> int:
    """统计图像中接近指定颜色的像素数（用于校验标签是否真的被绘制）。

    Qt 的 ARGB32 在小端内存中按 BGRA 排列，需反转前三个通道再比较 RGB。
    """
    bgr = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(
        img.height(), img.bytesPerLine() // 4, 4)[:, :, :3]
    rgb = bgr[:, :, ::-1].astype(int)
    target = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)])
    return int((np.abs(rgb - target).sum(axis=2) <= tol).sum())


class GuiSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "sample.csv"
        make_sample_csv(self.path, n=120)
        self._tmp_recent = tempfile.TemporaryDirectory()
        self._tmp_window = tempfile.TemporaryDirectory()
        self.store = DataStore()
        self.model = ChartModel(self.store)
        recent = RecentFiles(Path(self._tmp_recent.name))
        window_cfg = WindowConfig(Path(self._tmp_window.name) / "gui.json")
        self.win = MainWindow(self.store, self.model, recent=recent,
                              window_cfg=window_cfg)
        self.win.load_file(self.path)

    def tearDown(self) -> None:
        self.win.close()
        self._tmp.cleanup()
        self._tmp_recent.cleanup()
        self._tmp_window.cleanup()

    def test_window_loads_and_title(self) -> None:
        self.assertTrue(self.store.is_loaded)
        self.assertIn("sample.csv", self.win.windowTitle())
        self.assertEqual(self.win._info_win._title.text(), "测试股份（600827）")

    def test_add_and_render(self) -> None:
        self.model.add_series(["M21C", "M5C"], side="left")
        self.model.add_series(["收盘价"], side="right", target_name="M21C-M5C")
        self.win.show()
        self.app.processEvents()
        chart = self.win._chart_win
        self.assertEqual(len(chart._subwin_widgets), 1)
        self.assertFalse(chart.grab().isNull())

    def test_peak_label_render(self) -> None:
        # 勾选“峰值标签”（标签为可选开关，随收盘价一起加入）；渲染不崩溃
        self.model.add_series(["收盘价", "峰值标签"], side="left")
        self.win.show()
        self.app.processEvents()
        chart = self.win._chart_win
        self.assertGreaterEqual(int((self.store.get_peak_labels() == "T").sum()), 1)
        self.assertFalse(chart.grab().isNull())
        # 缩放不影响标签：缩小到全部数据（列宽极小）仍应正常渲染
        self.model.show_days = self.model.total_days
        self.model.set_offset(0)
        self.app.processEvents()
        self.assertFalse(chart.grab().isNull())

    def test_jump_label_render(self) -> None:
        # 勾选“跳开标签”→ 与峰值标签分层绘制
        self.model.add_series(["收盘价", "峰值标签", "跳开标签"], side="left")
        self.win.show()
        self.app.processEvents()
        chart = self.win._chart_win
        jumps = self.store.get_jump_labels()
        peaks = self.store.get_peak_labels()
        self.assertGreaterEqual(int((jumps == "I").sum()), 1)
        self.assertGreaterEqual(int((jumps == "D").sum()), 1)
        # 存在同日两种标签的场景
        self.assertTrue(any(j and p for j, p in zip(jumps, peaks)))
        img = chart.grab().toImage()
        self.assertFalse(img.isNull())
        # 跳开标签 I 橙 / D 蓝确实被绘制到画布上
        self.assertGreater(color_pixel_count(img, "#f58231"), 0)
        self.assertGreater(color_pixel_count(img, "#4363d8"), 0)

    def test_label_stack_no_overlap(self) -> None:
        size = 14.0
        eps = 1e-6
        # 只有峰值标签
        peak_top, jump_top, enclose_top, ol_top = label_stack_tops(
            300.0, 10.0, size, True, False)
        self.assertAlmostEqual(peak_top, 286.0)
        self.assertIsNone(jump_top)
        self.assertIsNone(enclose_top)
        self.assertIsNone(ol_top)
        # 只有跳开标签
        peak_top, jump_top, enclose_top, ol_top = label_stack_tops(
            300.0, 10.0, size, False, True)
        self.assertIsNone(peak_top)
        self.assertAlmostEqual(jump_top, 286.0)
        # 只有一字板标签
        peak_top, jump_top, enclose_top, ol_top = label_stack_tops(
            300.0, 10.0, size, False, False, False, True)
        self.assertAlmostEqual(ol_top, 286.0)
        self.assertIsNone(peak_top)
        # 峰值 + 跳开：跳开在上、峰值在下，互不相交
        peak_top, jump_top, _, _ = label_stack_tops(300.0, 10.0, size, True, True)
        self.assertLessEqual(jump_top + size, peak_top + eps)
        # 三层（峰值 / 跳开 / 包围）：包围在上，依次向下
        peak_top, jump_top, enclose_top, _ = label_stack_tops(
            300.0, 10.0, size, True, True, True)
        self.assertLessEqual(enclose_top + size, jump_top + eps)
        self.assertLessEqual(jump_top + size, peak_top + eps)
        # 四层（再叠加一字板）：一字板在最上
        peak_top, jump_top, enclose_top, ol_top = label_stack_tops(
            300.0, 10.0, size, True, True, True, True)
        self.assertLessEqual(ol_top + size, enclose_top + eps)
        self.assertLessEqual(enclose_top + size, jump_top + eps)
        self.assertLessEqual(jump_top + size, peak_top + eps)
        # 空间不足（四层贴顶）：整体下移，仍不重叠且在绘图区内
        peak_top, jump_top, enclose_top, ol_top = label_stack_tops(
            15.0, 10.0, size, True, True, True, True)
        self.assertGreaterEqual(ol_top, 10.0 - eps)
        self.assertLessEqual(ol_top + size, enclose_top + eps)
        self.assertLessEqual(enclose_top + size, jump_top + eps)
        self.assertLessEqual(jump_top + size, peak_top + eps)

    def test_ol_label_render(self) -> None:
        # 勾选一字板标签 OL
        self.model.add_series(["收盘价", "OL"], side="left")
        self.win.show()
        self.app.processEvents()
        chart = self.win._chart_win
        ols = self.store.get_ol_labels()
        self.assertGreaterEqual(int((ols == "Y").sum()), 1)
        img = chart.grab().toImage()
        self.assertFalse(img.isNull())
        self.assertGreater(color_pixel_count(img, "#f032e6"), 0)

    def test_enclose_label_render(self) -> None:
        # 勾选三种标签 → 三层堆叠绘制
        self.model.add_series(["收盘价", "峰值标签", "跳开标签", "包围标签"],
                              side="left")
        self.win.show()
        self.app.processEvents()
        chart = self.win._chart_win
        enc = self.store.get_enclose_labels()
        peaks = self.store.get_peak_labels()
        jumps = self.store.get_jump_labels()
        self.assertGreaterEqual(int((enc == "R").sum()), 1)
        self.assertGreaterEqual(int((enc == "G").sum()), 1)
        # 存在三种标签同日的场景（三层堆叠）
        self.assertTrue(any(e and j and p for e, j, p in zip(enc, jumps, peaks)))
        img = chart.grab().toImage()
        self.assertFalse(img.isNull())
        # 包围标签 R 紫 / G 青确实被绘制
        self.assertGreater(color_pixel_count(img, "#911eb4"), 0)
        self.assertGreater(color_pixel_count(img, "#008080"), 0)

    def test_global_highlight(self) -> None:
        self.model.add_series(["M21C"], side="left")
        self.model.add_series(["SNC"], side="left")
        self.win.show()
        self.app.processEvents()
        chart = self.win._chart_win
        sw0 = chart._subwin_widgets[0]
        day = self.model.offset
        chart.set_active_day(day, sw0, sw0.mapToGlobal(sw0.rect().center()))
        self.assertEqual(chart.active_day, day)
        self.assertIn("日期：", chart._float_win._date_label.text())
        chart.clear_active_day()
        self.assertIsNone(chart.active_day)

    def test_add_data_dialog(self) -> None:
        dlg = AddDataDialog(self.store, self.model, self.win)
        self.assertEqual(dlg.selected_columns(), [])
        items = [dlg._column_list.item(i) for i in range(dlg._column_list.count())]
        texts = [i.text() for i in items]
        self.assertGreaterEqual(len(items), 1)
        # 标签列作为可勾选的标注开关出现在列表里
        self.assertIn("峰值标签（标注）", texts)
        self.assertIn("跳开标签（标注）", texts)
        self.assertIn("包围标签（标注）", texts)
        self.assertIn("OL（标注）", texts)
        # 勾选标签后返回真实列名（去掉“（标注）”后缀）
        peak_item = next(i for i in items if i.text() == "峰值标签（标注）")
        peak_item.setCheckState(Qt.CheckState.Checked)
        self.assertEqual(dlg.selected_columns(), ["峰值标签"])
        peak_item.setCheckState(Qt.CheckState.Unchecked)
        items[0].setCheckState(Qt.CheckState.Checked)
        self.assertEqual(len(dlg.selected_columns()), 1)
        dlg.close()

    def test_label_switch_add_and_remove(self) -> None:
        # 勾选跳开标签：自动补收盘价作为标注基准，且不再重复添加
        sw = self.model.add_series(["跳开标签"], side="left")
        self.assertIn("跳开标签", sw.labels)
        self.assertTrue(any(s.column == "收盘价" for s in sw.series))
        self.model.add_series(["跳开标签"], side="left", target_name=sw.name)
        self.assertEqual(sw.labels.count("跳开标签"), 1)
        # 删除标注开关
        self.assertTrue(self.model.remove_series(sw, "跳开标签"))
        self.assertNotIn("跳开标签", sw.labels)

    def test_label_switch_persist(self) -> None:
        self.model.add_series(["收盘价", "跳开标签"], side="left")
        self.win._save_display_config()
        cfg = WindowConfig(Path(self._tmp_window.name) / "gui.json").load()
        cols = [s["column"] for s in cfg["sub_wins"][0]["series"]]
        self.assertIn("跳开标签", cols)
        # 重新打开文件后标签开关恢复
        self.win.load_file(self.path)
        sw = self.win._model.sub_wins[0]
        self.assertIn("跳开标签", sw.labels)

    def test_delete_data_dialog(self) -> None:
        self.model.add_series(["M21C", "M5C"], side="left")
        self.model.add_series(["峰值标签"], side="left", target_name="M21C-M5C")
        dlg = DeleteDataDialog(self.model, self.win)
        # 2 个数值数据源 + 自动补的收盘价（标注基准）+ 1 个标注
        self.assertEqual(dlg._series_list.count(), 4)
        dlg._series_list.item(0).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(dlg.selected_series(), [("M21C", "left")])
        dlg._series_list.item(3).setCheckState(Qt.CheckState.Checked)
        self.assertIn(("峰值标签", None), dlg.selected_series())
        dlg.close()
        self.assertTrue(self.win._action_delete_data.isEnabled())

    def test_recent_files_menu(self) -> None:
        rf = self.win._recent
        rf.clear()
        self.assertEqual(rf.list_files(), [])
        self.win.load_file(self.path)
        self.assertEqual(rf.list_files(), [str(self.path)])
        names = [a.text() for a in self.win._recent_menu.actions()
                 if not a.isSeparator() and a.text() != "清空最近文件"]
        self.assertIn(self.path.name, names)

    def test_display_config_saved_after_add(self) -> None:
        self.model.add_series(["M21C", "M5C"], side="left")
        self.win._save_display_config()
        cfg = WindowConfig(Path(self._tmp_window.name) / "gui.json").load()
        cols = [s["column"] for s in cfg["sub_wins"][0]["series"]]
        self.assertEqual(cols, ["M21C", "M5C"])
        self.assertEqual(cfg["show_days"], self.model.show_days)

    def test_zoom_saves_show_days(self) -> None:
        # 点击缩放（+）后 show_days 实时保存到 window 配置
        self.win._chart_win._btn_zoom_in.click()
        cfg = WindowConfig(Path(self._tmp_window.name) / "gui.json").load()
        self.assertEqual(cfg["show_days"], self.model.show_days)
        self.assertGreater(self.model.show_days, 21)

    def test_window_config_restores_columns_on_open(self) -> None:
        # 已有 window 显示配置时，打开 csv 文件依然显示这些列项和 show_days
        WindowConfig(Path(self._tmp_window.name) / "gui.json").save({
            "show_days": 30,
            "sub_wins": [{"series": [{"column": "M21C", "side": "left"},
                                     {"column": "收盘价", "side": "right"}]}],
        })
        self.win.load_file(self.path)
        self.assertEqual(self.win._model.show_days, 30)
        self.assertEqual(self.win._model.sub_wins[0].name, "M21C-收盘价")

    def test_display_config_updated_after_edit(self) -> None:
        self.model.add_series(["M21C", "M5C"], side="left")
        self.win._save_display_config()
        sw = self.model.get_subwin("M21C-M5C")
        self.model.remove_series(sw, "M21C")
        self.model.remove_series(sw, "M5C")
        self.win._save_display_config()
        cfg = WindowConfig(Path(self._tmp_window.name) / "gui.json").load()
        self.assertEqual(cfg.get("sub_wins"), [])


if __name__ == "__main__":
    unittest.main()
