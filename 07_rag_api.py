import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

load_dotenv()
client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url=os.getenv("ZHIPU_BASE_URL")
)

app = FastAPI()

# 1. 准备知识库并提前转好向量（在服务器启动时就做，不用每次请求都算）
knowledge_base = [
    "本店的镇店之宝是'神仙水'，主要成分是Pitera，适合油皮，价格是1540元。",
    "本店目前做活动，全场满1000减100，活动截止到本月底。",
    "敏感肌千万不要用含有酒精的护肤品，推荐使用'修护面霜'。"
]
print("正在将知识库向量化...")
resp = client.embeddings.create(model="embedding-2", input=knowledge_base)
doc_vectors = [data.embedding for data in resp.data]


# 定义相似度函数
def cosine_similarity(v1, v2):
    v1, v2 = np.array(v1), np.array(v2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


# 2. 定义 DTO
class ChatRequest(BaseModel):
    question: str


# 3. 流式生成器（包含 RAG 检索 + 流式大模型）
def generate_stream(question: str):
    # 第一层：RAG 检索
    q_resp = client.embeddings.create(model="embedding-2", input=[question])
    q_vector = q_resp.data[0].embedding
    scores = [cosine_similarity(q_vector, doc_vec) for doc_vec in doc_vectors]
    best_match_index = np.argmax(scores)
    best_doc = knowledge_base[best_match_index]

    # 第二层：组装 Prompt
    prompt = f"请严格根据以下参考资料回答用户问题。如果资料没有，请说不知道。\n参考资料：{best_doc}\n用户问题：{question}"

    # 第三层：流式调用大模型
    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )

    for chunk in response:
        text = chunk.choices[0].delta.content
        if text:
            yield f"data: {text}\n\n"


# 4. 暴露接口
@app.post("/rag/stream")
def rag_stream(request: ChatRequest):
    return StreamingResponse(generate_stream(request.question), media_type="text/event-stream")

#uvicorn 07_rag_api:app --reload