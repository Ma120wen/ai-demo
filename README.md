# AI Demo · 大模型应用入门

用智谱 GLM-4-Flash 走一遍「调用大模型 → 流式输出 → 封装接口 → RAG 检索增强」的最小闭环。
代码按步骤编号，每一步只比上一步多一点东西，方便对照学习。

## 学习路线

| 文件 | 学到什么 |
| --- | --- |
| `step1_raw.py` | 用 OpenAI SDK 直连智谱。本质就是发一个 POST 请求，理解 `choices[0].message.content` 在哪 |
| `ai_api.py` / `02_web_server.py` | 把调用搬进 FastAPI，用 `StreamingResponse` + SSE 把结果一块块吐给前端（原生 SDK 版） |
| `step2_langchain.py` | 同一个接口的非流式版本，配合 `step4_api.py` 对照，能看清「一次性 return」和「yield 逐块输出」的差别 |
| `step3_stream.py` | LangChain 的 `prompt \| llm \| parser` 链，控制台打字机效果，理解 Chain 的组合方式 |
| `step4_api.py` | LangChain 链 + FastAPI SSE 接口，把 Chain 直接接进生成器 |
| `step5_rag.py` / `06_rag_base.py` | RAG 核心三步：知识库向量化（embedding-2）→ 余弦相似度检索 top-k → 检索结果塞进 Prompt |
| `07_rag_api.py` | RAG + 流式接口合体，一个 `/rag/stream` 走完检索和生成 |
| `Text.py` | Python 面向对象小练习（父类/子类/多态），和上面的主线无关，可忽略 |

## 环境准备

```bash
pip install -r requirements.txt
copy .env.example .env   # Windows
# 然后把 .env 里的 ZHIPU_API_KEY 换成自己的密钥（https://open.bigmodel.cn/）
```

## 运行方式

脚本类（`step1_raw.py`、`step3_stream.py`、`step5_rag.py`、`06_rag_base.py`）直接跑：

```bash
python step1_raw.py
```

接口类用 uvicorn 启动，例如：

```bash
uvicorn 07_rag_api:app --reload
```

调用示例：

```bash
curl -X POST http://127.0.0.1:8000/rag/stream \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"大油皮用什么护肤品？\"}"
```

## 两个关键概念

- **流式（stream）**：模型不再等整段生成完才返回，而是边生成边吐 chunk。后端用 `yield`，按 SSE 规范拼成 `data: xxx\n\n`；前端用 `text/event-stream` 接收。
- **RAG（检索增强生成）**：先把自己的私有资料转成向量存起来，用户提问时也转成向量，算余弦相似度取最相关的几条，再拼进 Prompt，让模型「照着资料回答」而不是靠记忆瞎编。

## 安全说明

- API Key 一律从 `.env` 读取，代码中不出现明文；`.env` 已被 `.gitignore` 排除，仓库里只保留 `.env.example`。
- 如果密钥曾以明文形式出现在提交历史里，请尽快到平台后台作废并重新生成。
