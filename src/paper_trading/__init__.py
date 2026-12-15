# -*- coding: utf-8 -*-
"""模拟盘交易（paper trading）。

模块划分：
    config.py        读取 config/paper_trading.json
    data.py          股票池 / 交易日历 / 逐股连续行情（preprocessed + share 合并）
    infer.py         模型定位与逐日推理（口径与 src/train/verify.py 一致）
    engine.py        交易日循环 + 单笔交易账本 + 买卖撮合
    record.py        导出 *-paper-trading.csv
    paper_record.py  实盘每笔交易记录 CSV（record.paper_path，按模型分文件）

规则见 paper_trading.md。
"""
