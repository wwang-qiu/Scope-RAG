# 历史实验与定向修复入口

这里保留已结束的开发实验、试点评审和定向复测脚本，不作为日常启动入口。

| 类型 | 文件 |
| --- | --- |
| 历史检索实验 | evaluate_document_metrics.py、evaluate_dynamic_evidence.py、evaluate_retrieval_repair.py |
| 两组/三组历史对照 | run_comparison100.py、run_reference_comparison.py、retry_reference_failed.py |
| 裁判校准试点 | review_reference_axes.py |
| 单题定向复测 | recheck_shared_timing.py、recheck_mixed_workflow.py |
| 对应PowerShell入口 | start_comparison100.ps1、start_reference_comparison.ps1、start_reference_retry.ps1、start_review_axes.ps1、start_review_calibration.ps1 |

项目根目录仍是仓库根目录，移动后已修正路径与公共模块导入。部分脚本使用当时冻结的配置与输入，当前源码已变化时应拒绝运行，不能用新代码覆盖旧成绩；未验证这些旧实验在当前版本重新收费运行。

原始评测脚本与46个冻结Python文件的确切内容见`evaluation/frozen/acceptance100/`，仅用于历史哈希核验，不是第二套运行代码。此前智谱单样例记录位于`evaluation/history/dev_cases.json`。

日常入口留在`scripts/`：启动、采集、解析、切分、编码、Milvus、当前验收与离线报告复算。收费脚本不会由测试或归档操作自动执行。
