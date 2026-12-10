config/mail.json 邮件配置
{
  "smtp": {
    "server": "smtp.163.com",
    "auth_code": "TPxxv6LcCqUe43R2"
  },

  "mails": [ // 目标邮箱
    "lmr2887@163.com"
  ]
}

src/run.py 尽量调用现有功能接口，实现"weekday"功能：
1.使用 pull.json 拉取最新代码数据
2.使用 update.json 更新个股历史数据
3.使用 preprocess.json 更新预处理数据
4.使用 prediction.sh 估计最新股票的标签
5.将预测报告（pred_<date>/prediction.log）作为邮件正文，发邮件到目标邮箱
   （邮件内容与该报告完全一致：T/B 置信度前 10 列表 + 大盘/热门行业/热门票概况）
6."weekday"功能每个工作日 21:00 启动

数据新鲜度守门（防止"用昨天的窗口发今天的报告"）
------------------------------------------------
推理的数据源是 config/classify_train.json 的 data_source（preprocessed），
而不是 share。若最新交易日的原始数据晚于 preprocess 落地（典型：pull 拉取
当日日常更新文件超时），preprocess --update 会按"无新数据"跳过，于是
preprocessed 停在上一交易日，predict 切出的窗口尾端（= 标签锚点）滞后一天。

两道防线：
1. src/run.py：pull 失败不再立即终止（update 仍可能从 download 目录补齐），
   但 preprocess 成功后立即校验
       share 最新交易日  ← config/preprocess.json 的 weather.csv 末行日期
       preprocessed 最新日 ← 抽样个股 CSV 末尾日期的最大值
   两者不一致 → 终止后续 retrain/predict/boll/mail（退出码 3），提示重跑
   pull,update,preprocess；确认可接受滞后时可加 --allow-stale 强制继续。
2. src/prediction/predict.py：无论通过 run.py 还是直接调用，报告顶部都会写
      数据状态: 滞后 N 个交易日（share 最新 X，预处理好 Y）
   已同步时写"数据状态: 已同步（share 最新 X）"。

修复流程（正常）：等数据源可用后
    python3 scripts/run.py --steps pull,update,preprocess,predict,boll,mail
若 preprocess 已补齐而只差报告：
    python3 scripts/run.py --steps predict,boll,mail
