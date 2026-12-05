# Milvus与Attu

统一向量包为data/vectors/policies，当前404条向量及对应正文/元数据，512维float32。默认191条准入，213条隔离；491条父上下文由证据组装读取，不作为另一组491向量入库。

## 启动与校验

从项目根目录运行：

```powershell
docker compose -f deploy/milvus/compose.yaml up -d
docker compose -f deploy/milvus/compose.yaml ps
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe scripts/milvus_policy.py import
.\.venv\Scripts\python.exe scripts/milvus_policy.py verify
```

Compose固定Milvus 3.0.5、Attu 3.0.0，并包含etcd、MinIO与持久卷。客户端版本见requirements-windows.txt。宿主连接http://127.0.0.1:19530，CLI可用--uri覆盖；不随意删除持久卷。

当前集合scope_policy_candidates_64052ee03900df8f。集合名由快照决定，恢复数据后以verify结果为准，不再使用旧集合cc80180ee5a1fb5c。采用FLAT精确检索与COSINE；没有近似索引召回率或百万级性能结论。

## 可视化查看

打开http://127.0.0.1:3000，Attu连接standalone:19530（容器内地址），在数据浏览器展开default数据库，再选当前集合。每行含chunk_id主键、vector、text、source_id、seller_type、product_category、review_status、snapshot、index_admission_approved和metadata。

“数据”页过滤示例：`chunk_id == "chunk_147eba8e7c0534fb67ddec52"`。Metrics选择“无”查看正文，count(*)只看计数。向量展开后是512个数，不是答案；回答依据来自对应text及来源。

## 检索和问答

```powershell
.\.venv\Scripts\python.exe scripts/milvus_policy.py search "轮胎安装后能无理由退货吗" --seller-type self_operated --category automotive --method rerank --top-k 5
.\.venv\Scripts\python.exe scripts/milvus_policy.py evidence "轮胎安装后能无理由退货吗" --seller-type self_operated --category automotive --method rerank --top-k 5
```

search/evidence直接使用数据库和本地模型；不需要收费生成API。默认search为dense且top-k=3，需要混合重排时显式设置上述参数。在线问答由自适应策略决定召回和证据条数，不能用search默认前三解释整个项目。

先启动8002后端后再问答：

```powershell
.\.venv\Scripts\python.exe scripts/milvus_policy.py ask "京东自营轮胎安装后还能无理由退货吗？" --seller-type self_operated --category automotive --strategy single
```

ask复用API，不单独提示输入模型密钥；密钥在后端。--allow-candidates仅用于开发，不作为默认质量演示。父上下文和已登记的必要例外会在证据组装中补入，不保证所有例外均已登记。

检索消融使用本地精确向量参考，在18道已知开发题上比较dense、hybrid、rerank；它不是Milvus服务性能测试。原始评测快照不覆盖成当前集合，见[评测说明](../../docs/evaluation.md)。
