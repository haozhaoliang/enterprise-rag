# Enterprise RAG 企业文档知识库

[English](README.md) · [快速启动](docs/public/QUICKSTART.md) · [架构](docs/public/ARCHITECTURE.md)

面向本地文档检索、问答演示与引用核对的工程 MVP。支持 PDF 文本层、TXT、Markdown，
通过统一服务连接 CLI、FastAPI 与 Streamlit，展示从上传、建库到检索、答案摘录和来源定位的完整流程。

**默认为离线模拟**：Embedding 使用确定性词面哈希特征，答案为带标识的证据摘录。
显式设置 `ENTERPRISE_RAG_MODE=online` 后，可选用百炼兼容的真实 Embedding/LLM，
并可单独启用 Jina 重排。扫描 PDF 可选使用本地 Tesseract OCR。

## 已实现

- 文档校验、内容去重、固定窗口切片；稳定 ID、字符偏移、PDF 物理页码、文本行号。
- FAISS 归一化内积检索、BM25Plus、RRF 混合检索；英文词和中文字符双字组合分词。
- 索引摘要验证、原子切换、单写者锁；启动加载，查询复用内存索引。
- 有界证据、引用校验、无证据拒答、基础提示注入筛查及统一异常。
- Streamlit 上传、建库、文档列表、策略切换、问答、引用和耗时展示。
- 百炼兼容的真实 Embedding/LLM，Jina 重排，以及扫描 PDF 的可选本地 OCR。
- 有界企业术语词典，仅扩展检索查询，不修改发送给生成模型的原问题。
- 线上能力显式开启；密钥只从 `ENTERPRISE_RAG_*` 环境变量读取，不自动加载 `.env`。

## 本地启动

验证环境为 Intel macOS 15.8.3、Python 3.11.15、uv 0.13.5。已有解释器后执行：

```sh
uv sync --locked --extra api --extra ui --group dev --no-python-downloads
uv run --offline --no-sync enterprise-rag build --input-dir examples/documents
uv run --offline --no-sync streamlit run src/enterprise_rag/ui.py
```

访问 `http://127.0.0.1:8501`。使用自有合成样例，或上传受信任的 TXT/MD/文本 PDF 后建库。
建库替换当前文档集合；另一个进程的 API 需要重启才能切换快照。

```sh
uv run --offline --no-sync enterprise-rag query --question "设备归还期限" --strategy hybrid
uv run --offline --no-sync enterprise-rag list
uv run --offline --no-sync uvicorn enterprise_rag.api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

离线模式无需 API Key，也不自动读取 `.env` 或全局凭据。线上及 OCR 配置示例见
`.env.example`；需要由运行环境显式导出。
API 提供健康检查、文档列表及问答接口；所有入口复用同一业务逻辑。

## 实际界面

![知识工作台](docs/public/screenshots/workspace.png)
![答案与物理页码引用](docs/public/screenshots/answer.png)

截图来自真实本地服务，不是设计稿。可问“equipment return deadline”或“hotel allowance nightly limit”；
后者应展示合成 PDF 的物理第 2 页。

## 测试和对照

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
.venv/bin/python scripts/benchmark_retrieval.py
```

[验证结果](docs/public/VALIDATION.md)记录实际测试范围与限制。
7 份原创文档、9 个可回答问题的词面检索 smoke 中，Top-5 命中为 dense 6/9、BM25 9/9、hybrid 9/9。
另一个库外问题单列。该小样例是工程回归，不是独立语义评估，不代表生产准确率。

## 边界与后续

单用户、本机 CPU、单知识库；每文件最多 10 MiB、最多 100 文件及 5,000 chunks。
本地 OCR 依赖 Poppler `pdftoppm`、Tesseract 及对应语言包；暂不支持复杂表格重建、多租户或公网部署。
中文双字组合不是词典语义分词。
提示注入筛查存在漏报与误报；引用 ID 有效不代表答案事实必然正确。

聊天、Embedding 和 Rerank 的端点、区域、凭据与套餐须分别核验，
不能假设一个 Token Plan 覆盖全部服务。真实业务上线前仍需专门的效果、成本和数据合规评估。

本人有权授权的应用代码及原创合成样例采用 [MIT License](LICENSE)。第三方算法及依赖不属于个人原创，
[第三方说明](THIRD_PARTY_NOTICES.md)保留上游归属与各自许可证。仓库不包含未授权的第三方源码、真实业务数据或凭据。
