# 脚本入口

以下命令均在项目根目录执行。先按README准备依赖、外部模型及本地资料。

| 阶段 | 入口 | 注意事项 |
| --- | --- | --- |
| 启动网页/API | start_web_api.ps1 | 隐藏输入密钥，保持终端运行 |
| 材料盘点与采集 | inspect_materials.py、collect_policy.py | 官方清单及来源哈希 |
| 解析与图片 | parse_policy.py、download_images.py、batch_policy_images.py、recognize_image_local.ps1、assemble_image_tables.py | batch_policy_images使用Paddle独立环境，recognize_image_local是Windows OCR；结果需核对 |
| 切分及准入 | audit_scope.py、split_materials.py | 不放宽隔离规则 |
| 编码、导入及验证 | build_material_vectors.py、milvus_policy.py | 文字变化须重编码；import和verify分开 |
| 元数据审核更新 | refresh_reviewed_index.py | 仅在检索正文未变时复用原向量，会发布快照 |
| 检索开发对照 | evaluate_ablation.py、evaluate_policy_relations.py | 已知开发题，不作外部盲测 |
| API与工作流验证 | evaluate_adaptive.py、smoke_extensions.py、verify_live_extensions.py、verify_workflow_connections.py | live入口可能调用收费模型；先阅读脚本 |
| 最终历史报告复算 | finalize_acceptance_report.py | 不调用API；需要完整本地报告，核验原代码归档 |
| 冻结验收入口 | run_acceptance100.py、followup_acceptance100.py | 已结束的实验不重复采样；代码变化后须新实验配置 |
| 资料交付包 | package_data.py | 不包含密钥、模型权重和数据库卷 |

公共评测设施位于`src/scope_rag/evaluation_support.py`，当前脚本不再从旧实验脚本导入类或锁。历史入口、旧试点和单题复测位于[history/](history/README.md)。
