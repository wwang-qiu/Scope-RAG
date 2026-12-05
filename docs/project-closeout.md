# 项目收尾记录

日期：2026-12-05。交付范围：可用于演示与面试的本地电商售后政策RAG项目。

## 已完成

- 统一17篇政策的解析、结构切分、向量化、Milvus入库和来源追溯；404块中191块默认准入，213块隔离，不把隔离数当OCR错误数。
- 范围过滤、混合召回、RRF、BGE重排、结构限定和父上下文补齐；固定交流、单轮与有界多轮问答。
- DeepSeek结构化生成、引用一致性及有限条件检查；LangGraph与模拟业务工具、受控Skill、MCP、可选记忆衔接。
- FastAPI与React本地界面；本轮170项自动化回归通过，TypeScript检查及生产构建通过。
- 两组各100题的首次运行、单独15条失败补测、77条首次记录及15条补测记录审计，最终摘要可复算。

## 最终交付入口

| 文件 | 用途 |
| --- | --- |
| README.md | 能力、启动、边界与最终指标入口 |
| docs/evaluation.md | 指标定义、分母、历史实验、首次失败及补测 |
| docs/demo-and-interview.md | 演示顺序、面试回答与简历表述 |
| evaluation/acceptance100-summary.json | 可随代码提交的最终汇总、原始输入摘要 |
| evaluation/acceptance100-audit.json | 首次及补测审计意见，含裁判分歧 |
| scripts/finalize_acceptance_report.py | 本地无API复算与一致性检查 |

完整原始答案、证据、失败分析和最终报告位于`evaluation/reports/acceptance100/`。该目录被Git忽略，公开摘要不代表自动公开完整本地资料。原始失败、旧评分和旧补充均保留。未重新收费测试、未改冻结题集、未在收尾期间调整生产算法来提高这批分数。

## 验收边界和已知限制

首次有效答案为87/100与98/100，不是100%可用。15条单独补测后6条基础组仍失败，错误类型与调用数已归档，但原日志缺具体校验原因。结束本轮实验不代表已修复这些根因；后续若修复需新实验单列，不能覆盖当前结果。

模型辅助评审仍有条件完整性、边界句及引用错配分歧。Faithfulness不是答案正确率；优化组91份事实回答未观察到确认unsupported不等于线上零幻觉。评测是已知政策的新查询措辞，不是外部盲测，也没测统计显著性。

当前仅本机运行；业务工具使用模拟订单，不提交真实退款或售后。政策时效、完整冲突优先级、公网鉴权与租户隔离、流式、高并发和全新机器复现不在已完成范围。历史服务连接拒绝的根因也未确证。不得描述为企业线上生产系统。

## 简历推荐写法

**Scope-RAG｜电商售后政策问答系统**

- **知识构建：** 统一处理17篇官方政策正文与图片表格，按章节、表格逻辑行及流程边进行结构切分，生成404个知识块；通过适用范围、审核准入与来源定位降低规则误用。
- **检索优化：** 基于BGE向量检索与BM25混合召回，结合RRF融合、BGE重排及条件上下文补全；在100题自建评测中的80道可回答题上，块级Precision@1由83.75%提升至95.00%，Recall@3由78.33%提升至96.04%。
- **回答与校验：** 实现直接交流、单轮及有界多轮检索，输出带来源引用的结构化答案，结合证据不足处理与最多一次校验修正；有效回答的模型辅助评审及来源复核口径下，声明级Faithfulness由97.08%提升至98.64%。
- **工程实现：** 使用FastAPI、React提供本地问答界面，以LangGraph衔接政策检索与模拟业务工具，支持逐任务部分完成和可选SQLite记忆；170项自动化回归通过。

篇幅不足时保留知识构建、检索优化与工程实现三条。幻觉率不写0%或下降100%，不照搬参考项目的数据，不声称所有代码从零原创；开源复用及许可见THIRD_PARTY_NOTICES.md。





## 2026-12-05 结构整理

1. 当前文档只保留当前能力和最终指标；历史实验、工作流开发过程归档到`docs/history/`。
2. `src/scope_rag/evaluation_support.py`统一精确检索参考、评审客户端、互斥锁与历史代码核验。当前入口不再导入旧实验脚本。
3. 14个历史或单题修复入口归档到`scripts/history/`；早期单样例移到`evaluation/history/dev_cases.json`。
4. 在线、离线解析、OCR与开发依赖拆分到`requirements/`。旧全量快照保留在`requirements/history/windows-full-20261204.txt`，当前环境未卸载或重新安装依赖。
5. 新增8项重构边界测试后共170项通过；全项目Ruff、TypeScript及生产构建通过；在线依赖入口在现有环境的离线dry-run通过，不代表全新机器复现。

原指标对应的46个Python文件在`evaluation/frozen/acceptance100/code/`按原路径保存，manifest绑定原评测配置与文件哈希。它不是第二套运行入口，不能当作重构后重新测出的成绩。

完整首次答案和补测结果未变。最终复算允许使用已验证的原代码快照核对旧输入；新收费评测仍必须匹配当前代码和新冻结配置，不允许拿归档绕过运行检查。

## 新增审计产物位置

- `evaluation/reports/acceptance100/manual-audit-final.json`：77条首次记录审计，含15条没有有效答案的失败记录。
- `evaluation/reports/acceptance100/review-supplements-final.json`：失败评审的来源补充，旧补充保留。
- `evaluation/reports/acceptance100/failure-analysis.json`：首次失败、单次补测和根因信息缺口。
- `evaluation/reports/acceptance100/generation-followup/source-audit.json`：15条补测审计。
- `evaluation/reports/acceptance100/combined-reviews.json`：原模型判定与缺失评审补充的组合视图。
- `evaluation/reports/acceptance100/final-report.json`：最终本地报告；公开副本为`evaluation/acceptance100-summary.json`。

本轮新增入口和目录清单见`scripts/README.md`、`scripts/history/README.md`、`requirements/README.md`。原始资料、向量、密钥、模型与本机环境仍不随代码提交。
