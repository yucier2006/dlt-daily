# 大乐透研究 V2.2 · 自动更新

统计研究与前瞻检验，不预测号码，不建议投注。每组号码的一等奖理论概率均为 1/21,425,712。

GitHub 每天自动运行两次：从两个公开档案取新开奖（两个一致才写入），给已冻结的预测打分，在下一期开奖前冻结新预测，并更新网页。冻结记录随每次提交保存在 Git 历史里，时间戳可查，事后无法悄悄改动。

## 档案没更新时手动录入
Actions → 更新大乐透 → Run workflow，在输入框填入（数字换成官方开奖号码）：

    26148 2026-12-26 1 2 3 4 5 6 7

平时留空直接点 Run workflow，就是立即更新一次。

## 文件
- index.html：网页（自动生成）
- dlt_history.csv：开奖数据库
- DLT_V22.py、dlt_model.py：模型
- v22_results：冻结记录与评分；forecast_log.json、reference_log.json 请勿手动修改
- v21_results：V2.1 的原始记录，只读
- update.yml：自动运行配置的备份，实际生效的是 .github/workflows/update.yml
