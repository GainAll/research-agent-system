# Research Agent System

一个本地单用户科研助手原型。可从公开文献源查找论文或手动导入 PDF，构建本地知识库，再生成带引用的调研报告或回答文献问题。

## 功能

- 文献发现与导入：公开文献检索、PDF 解析、切分与索引。
- 证据检索：BGE-M3、ChromaDB，以及结合 BM25 的混合检索。
- Agent 流程：LangGraph 编排检索、生成、引用检查、反馈修订与人工审核。
- 本地界面：React / TypeScript / Vite，后端为 FastAPI。

## 本地运行

需要 Python 3.12、Node.js 22.12 或更新的受 Vite 支持版本，以及可用的 DeepSeek API Key。首次下载依赖和模型需要网络。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python scripts/download_model.py
```

在本机 `.env` 填写 `DEEPSEEK_API_KEY`，必要时调整 `DEEPSEEK_MODEL`。在项目根目录启动后端：

```sh
.venv/bin/python -m uvicorn research_agent.api.server:app --host 127.0.0.1 --port 8010
```

另开终端：

```sh
cd frontend
npm ci
npm run dev
```

访问 <http://127.0.0.1:5173/>。安装依赖后可在根目录运行 `.venv/bin/python -m unittest discover -s tests -v`；在 `frontend/` 运行 `npm run build`。

## 使用边界

- 这是本地原型，不是线上演示或多用户服务。仅监听回环地址，不应直接暴露给公网。
- 解析与索引在本地；调用配置的模型 API 时，问题和检索片段可能发送给该服务。请使用获准处理的资料。
- 引用与审核辅助人工核验，不保证结论或来源准确。公开版本不含实验代码执行入口，也不附带密钥、模型权重、私人论文、向量库或运行记录。
