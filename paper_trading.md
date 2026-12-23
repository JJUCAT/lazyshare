模拟盘交易策略配置文件：config/paper_trading.json
{
"buy": {
"short_selling" // 是否做空，目前不考虑（配置为 true 时直接报错，不实现）
"cash_pooling" // 总资金池（元）；缺省 / null 表示资金无限，不做现金约束
"budget" // 单笔买入金额上限（元），按实际成交价取整手；一手金额超过 budget 时仍买 1 手
"AI": {
"label" // 买入标签，默认 "B"
"less_confidence" // 买入标签的最低置信度
"top" // 当天全市场所有买入信号按置信度从高到低排序，取前 top 个股票买入
},
"prohibitions":{
"max_price" // 最高价格，信号日收盘价 >= max_price 的股票不买
"ST" // 是否禁止买 ST，*ST 股票，true 表示禁止
"new" // 是否禁止买新股，true 表示禁止（新股 = 上市未满 60 个交易日）
}
},
"sell": {
"timeout" // 单笔持仓最长多少个交易日（买入成交日记为第 1 个交易日），到期清仓
"max_take_profit" // 最大止盈线 = (C-B)/B，单位 %，B 是单笔买入成交价，触发清仓
"max_stop_loss" // 最大止损线 = (C-B)/B，单位 %，B 是单笔买入成交价，触发清仓
"max_drawdown" // 最大回落阶梯，单位 % 的负数数组，必须严格递减（如 [-10, -15, -20]）；
               // 回落幅度 = (C-H)/B，B 是该笔买入成交价，C 是当日收盘价，
               // H 是买入日至今（含当日）最高价；
               // 每档触发卖出剩余的一半，最后一档触发清仓；空数组表示关闭该阶梯
"AI": {
"label" // 卖出标签，默认 "T"
"less_confidence" // 卖出标签的最低置信度
"mount" // 卖出仓位占比（按该笔剩余股数计算，不足 1 手清仓）
},
"weed_out": {
"hold_days" // 资金不足时允许淘汰的持仓最少交易日数；缺省 / null 表示关闭淘汰
}
},
"record": {
  "models": "~/ws/lazyshare/models",             // 模型目录，取其中最新的 .pkl
  "dataset": "~/data/ashare/dataset",            // 切片目录：提供股票池与交易日历
  "preprocessed": "~/data/ashare/preprocessed",  // 预处理目录：提供逐日连续特征（LU/OLU/是否ST/收盘价/峰值标签）
  "days": 90,                                    // 模拟盘交易区间长度（交易日，不含预热段）
  "share": {
    "path":"~/data/ashare/share",                // 原始行情目录：提供开盘价 / 最高价 / 最低价
    "item": [
      "日期",
      "代码",
      "名称",
      "所属行业",
      "开盘价",
      "最高价",
      "最低价",
      "收盘价",
      "成交量"
    ]
  },
  "paper_path": "~/data/ashare/paper_trading",   // 测试（回测）每笔交易记录 CSV 目录
  "drill_path": "~/data/ashare/drill_trading"    // weekday 演习模拟交易目录（CSV + state JSON）
},
"output": "test_output/paper_trading_record"     // 记录输出根目录（相对项目根目录）
}

# 数据来源与区间

1.股票池取自 record.dataset 下的一级子目录（已切片的股票）；逐日连续特征取自 record.preprocessed；
  开盘价 / 最高价 / 最低价取自 record.share（按股票代码匹配文件，注意 preprocessed 与 share
  的文件名可能因全角字符不同，因此按代码前缀匹配）。
2.交易日历 = 股票池内所有股票日期的并集；模拟盘的开始 / 结束日期对所有股票完全一致，
  从日历中随机取 record.days 个连续交易日作为交易区间。
3.交易区间之前额外取形态窗口长度（seq_len）个交易日作为预热段：只推理、不交易。
4.涨跌停判定直接使用预处理列 OLU（开盘涨跌幅利用率）：OLU >= 0.999 视为开盘涨停，
  OLU <= -0.999 视为开盘跌停（带浮点容差，涨停价按分四舍五入后 OLU 未必严格等于 1）。
5.新股判定：该股票在 preprocessed 中的首个交易日为上市日，信号日距上市日不足 60 个交易日即视为新股。

# 买入策略

1.模型输出标签，买入标签的股票以 K+1 日开盘价买入，买入只能是整手数：科创板（688/689）
   一手 200 股，其他一手 100 股。
   buy.budget 是单笔买入金额上限（元），按实际成交价计算：
   买入手数 = max(1, floor(budget / (成交价 x 一手股数)))；一手金额超过 budget 时
   忽略预算仍买 1 手。当天 top 只股票各自独立享有 budget 预算；
   配置 buy.cash_pooling 后受总体现金约束（见「资金约束与淘汰」），
   缺省 / null 时资金无限，不做现金约束。
2.买入候选 = 当天全市场所有置信度 >= less_confidence 的买入标签信号，剔除 ST / 新股 /
   信号日收盘价 >= max_price 的股票后，按置信度从高到低取前 top 只。
3.同一只股票可以重复买入：不同交易日的信号各自开一笔独立交易，成本 / 买入日 / 收益分别记录。
4.开盘涨停板无法买入：成交日 OLU >= 0.999 时放弃该信号，不顺延、不追高。
5.成交日该股票无行情（停牌 / 退市）时同样放弃该信号。

# 卖出策略

1.每笔交易独立判定：超时 / 最大止盈 / 最大止损 / 最大回落都只看该笔自己的买入价、
   买入日与自身的持仓记录（C 为当日收盘价，B 为该笔买入成交价）。
2.判定顺序（同一笔同日只执行第一条命中的规则）：
   超时 → 最大止盈 → 最大止损 → 最大回落阶梯 → 卖出标签。
   成交价分两种口径：
   - 超时 / 最大止盈 / 卖出标签：K 日收盘后判定，K+1 日开盘价成交（见第 3、6 条）；
   - 最大止损 / 最大回落阶梯：**当日触发**，K 日收盘后判定命中即以 K 日收盘价成交，
     不等次日开盘；这两种规则在**买入成交当天不触发**（买入成交日记为第 1 个交易日，
     即从第 2 个交易日起才判定）。
3.超时：单笔持仓最多 timeout 个交易日，最后必须卖出（买入成交日记为第 1 个交易日，
   第 timeout 个交易日收盘后判定，次日开盘价强平）。
4.最大止盈 / 最大止损：按买入成交价判定，(C-B)/B >= max_take_profit 或
   (C-B)/B <= max_stop_loss 时清仓。其中最大止盈按 K+1 日开盘价成交；
   最大止损当日触发，按判定当日（K 日）收盘价成交，买入当天不触发。
5.最大回落阶梯 max_drawdown（数组，负数、严格递减）：
   - 当日触发：判定命中即以当日（K 日）收盘价成交，买入当天不触发；
   - 回落幅度 = (C-H)/B，其中 B = 该笔买入成交价，C = 当日收盘价，
     H = 该笔买入日至今（含当日）的最高价（share 原始最高价的最大值）；
   - 每个档位只触发一次，按数组顺序逐级递进；已消费的档位不再判定，价格反弹创新高也不回退；
   - 单日只触发最深的一档：同一天同时满足多档时，只执行最深档的动作，不累计减仓；
   - 命中最后一档 → 清仓；命中其他档 → 卖出该笔剩余股数的一半（科创板 200 股 / 其他
     100 股整倍数向下取整；不足 1 手时全部卖出，与卖出标签规则一致）。
6.卖出标签（AI）：模型输出卖出标签且置信度 >= less_confidence 时，以 K+1 日开盘价卖出
   mount 占比。mount 按该笔当前剩余股数计算，科创板按 200 股整倍数、其他按 100 股整倍数
   向下取整；不足 1 手或卖出后剩余不足 1 手的股数，连带一同卖出。可重复触发，直到清仓。
7.同一只股票出现卖出标签时，按 FIFO 只作用于最早的一笔未平仓交易；最大回落阶梯不同，
   对每一笔未平仓交易各自按自身的最高价分别判定。
8.同一笔交易同一时间只允许一条待执行的卖出指令：指令挂起期间不再重复判定，避免重复下单。
   当日触发的卖出（最大止损 / 最大回落阶梯）不存在挂起指令，按当日收盘价直接成交。
9.开盘跌停板无法卖出：成交日 OLU <= -0.999 或无行情时，该笔卖出指令挂起，逐日在下一个开盘价重试。
   该限制只作用于次开盘价成交的指令（超时 / 最大止盈 / 卖出标签）；当日触发的卖出按收盘价成交，
   不受开盘涨跌停限制。

# 资金约束与淘汰（cash_pooling / weed_out）

1. buy.cash_pooling 是起始总资金（元）；缺省 / null 时资金无限，不做任何现金约束，
   也不触发淘汰。
2. 现金余额 = cash_pooling - 累计买入金额 + 累计卖出回款（不含手续费）。
3. 挂单日（K 日收盘后）估算可用现金 = 现金余额 + 在途卖单按 K 日收盘价的预估回款；
   买入候选按置信度从高到低逐个校验，估算买入金额 = K 日收盘价 x 按 buy.budget
   取整手的股数。
4. 估算不足时触发淘汰（sell.weed_out.hold_days）：
   - 候选 = 未平仓、未挂卖单、hold_days >= hold_days 且浮亏（K 日收盘价 < 买入价）的持仓；
   - 按浮亏比例 (C-B)/B 从大到小（亏得最多优先）卖出一笔，用 K 日收盘价 x 剩余股数
     估算回款；仍不足再卖下一笔，直到够或候选用完；
   - 淘汰卖出挂 K+1 日开盘价成交（跌停 / 无行情按现有规则挂起逐日重试），
     sell_reason 写 weed_out，整笔剩余股数清仓；
   - 仅当估算回款足够覆盖该笔买入时才提交淘汰卖单，仍不足则整批放弃，不卖出。
5. 仍不足且没有可淘汰持仓时：该笔买入放弃（隔日不买入、不排队），其余候选继续判定。
6. K+1 日开盘先执行卖出（含 weed_out）再执行买入，买入按实际开盘价与实际现金复核；
   若 weed_out 卖单挂起未成交（如开盘跌停），回款未到账，对应买入因现金不足放弃。
7. 淘汰只看 K 日收盘结果（持仓 / hold_days / 浮亏 / 估算回款），K+1 开盘价只用于实际成交。

# 收益统计

1.成本：单笔买入价 x 买入股票数目。
2.单笔收益：该笔已卖出金额 + 剩余股数 x 当前收盘价。
3.单笔利润：单笔收益 - 成本；整笔清仓后即为该笔最终利润。
4.组合利润：所有单笔利润之和（含未平仓交易的浮盈）。
5.只考虑买卖价格，不考虑手续费印花税。
6.交易区间的最后一个交易日：所有未平仓交易按当日收盘价清仓并计入利润。

# 交易记录

1.输出目录 test_output/paper_trading_record/模型名-数据开始日期-数据结束日期
2.从 share 目录拷贝持仓期间的股票的数据。补充列项"交易"，买入标记"B"，卖出标记"S"。
   同日既有买入又有卖出时，买入与卖出各写一行。列项"成交价"。列项"持仓股票数目"。
   列项"利润"（该股票当日全部单笔利润之和，含浮盈）。
   一支股票一个文件，命名：股票名-paper-trading.csv。
3.gui 打开 *-paper-trading.csv 文件要画出 k 线，交易标记。gui 第二个曲线窗口，
   左侧轴画持仓股票数目柱状图，右侧轴画利润曲线。
4.用 record.models 目录中最新模型，在 record.dataset 目录中随机截取 record.days 连续的数据测试。
5.模拟盘在每个交易日收盘后用模型推理，次日以开盘价交易。

# 每笔交易记录 CSV（paper_path / drill_path）

`record.paper_path` 是模拟盘回测测试的保存路径；`record.drill_path` 是 weekday.sh
发出邮件后用 AI 全量预测做演习的保存路径。两者共用下面的 CSV 结构与文件名规则：

    <paper_path 或 drill_path>/<模型名>-paper-trading-trades.csv
    超过 1000 笔买入后新建 <模型名>-paper-trading-trades-2.csv（同笔买入的后续卖出
    始终留在该笔买入所在的同一个文件）

一行 = 一次卖出事件：一笔买入分 N 次卖出就写 N 行（尚未卖出时保留 1 行买入行）。
首行携带买入字段，后续卖出行 `buy_date / buy_price / buy_shares / buy_reason / buy_conf`
写 `-`，表示沿用同 `trade_id` 的买入行；`code / share_name` 每行重复。

列项（固定顺序）：

| 列 | 说明 |
| --- | --- |
| trade_id | 买入交易 id，记录内唯一，脚本生成；为空（手动添加买入）时自动补全 |
| code | 股票代码，如 688001.SH / 000001.SZ |
| share_name | 股票名 |
| buy_date | 买入成交日 YYYY-MM-DD |
| buy_price | 买入成交价 B |
| buy_shares | 买入股数 |
| buy_reason | 买入理由：`ai`（AI 买入信号）或 `MANUAL` |
| buy_conf | 买入信号置信度（手动留空） |
| sell_seq | 该笔买入的第几次卖出（从 1 开始） |
| sell_date | 卖出成交日 YYYY-MM-DD |
| sell_price | 卖出成交价 |
| sell_shares | 卖出股数 |
| sell_reason | 卖出理由：`timeout` / `max_take_profit` / `max_stop_loss` / `max_drawdown:<档位>` / `ai` / `eod_close` / `weed_out` / `MANUAL` |
| sell_conf | 卖出信号置信度（非 AI 卖出留空） |
| remain_shares | 本次成交后的剩余股数（首行初始等于 buy_shares，清仓后为 0） |
| high_price | 买入日至该行卖出日的最高价 H（每行快照，脚本每日刷新未清仓交易的最新一行） |
| current_price | 最新价格标记：未清仓交易的最新一行每日收盘刷新为当日收盘价，卖出行填卖出成交价 |
| hold_days | 持仓交易日数（买入日为 1，每行快照） |
| profit | 卖出行 = 单次卖出已实现盈亏 (sell_price - buy_price) * sell_shares；尚未卖出的行按 current_price 记浮盈 (current_price - buy_price) * remain_shares（元，不含手续费） |

状态机字段 `remain_shares / high_price / current_price / hold_days` 为每行快照；
每日收盘后只更新未清仓交易的最新一行（最高价取历史最大值，current_price 取当日收盘价
并据此重算未卖出行的浮盈，hold_days 按交易日历计，买入日为 1）。
`max_drawdown` 的档位值合并写入 `sell_reason`（如 `max_drawdown:-10`）。

# weekday 演习（record.drill_path）

1. `src/prediction/predict.py` 除 `prediction.log`（T/B 前 10）外，额外输出
   `pred-<date>/predictions.csv` 全量股票预测（`src_name / code / name / pred /
   conf / date / model`），供演习读取。
2. `weekday.sh` 在 `mail` 之后执行 `scripts/drill_trading.py`：
   - 读取 `drill_path` 已有交易记录与 `<模型名>-drill-state.json`（`last_date` +
     pending 买单 / 卖单），判断当前持仓与挂单；
   - 严格沿用模拟盘 K+1 规则：K 日收盘出信号 / 判定，K+1 日开盘成交；最大止损 /
     最大回落按 K 日收盘价当日成交，买入当天不触发；开盘涨停放弃买入，开盘跌停
     卖出挂起逐日重试；买入按成交价与 `buy.budget` 取整手（至少 1 手）；
   - 配置 `buy.cash_pooling` 后按现金约束 + `sell.weed_out.hold_days` 淘汰：
     K 日收盘估算可用现金（现金余额 + 在途卖单预估回款），不足时淘汰亏损最大且
     持有达标的持仓并挂 K+1 开盘卖出，仍不足则该笔买入放弃（隔日不买入）；
   - 当日收盘后更新未清仓交易的 `remain_shares / high_price / current_price /
     hold_days` 快照，未卖出的行按 `current_price` 把浮盈写进 `profit`；
   - 交易记录写回 `<drill_path>/<模型名>-paper-trading-trades.csv`，pending 与
     `last_date` 写回 `<drill_path>/<模型名>-drill-state.json`；
   - 同一交易日重复运行按 `last_date` 幂等跳过；若上次处理日后有多个交易日，
     按交易日历依次补跑；
   - 当日交易已处理完后要再刷一次持仓快照（`current_price` / 浮盈 / `high_price` /
     `hold_days`），用 `scripts/drill_trading.py --refresh`：只刷新未清仓交易的最新一行
     并写回 CSV，不下单、不推进 state。
