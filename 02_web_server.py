import os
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


class ChatRequest(BaseModel):
    question: str


# 👇 关键1：这是一个生成器，每次大模型吐一个字，它就 yield 给前端
def generate_stream(question: str):
    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=[{"role": "user", "content": question}],
        stream=True  # 👈 关键2：开启流式
    )

    # 遍历大模型吐回来的每一小块
    for chunk in response:
        text = chunk.choices[0].delta.content
        if text:
            # 👈 关键3：按 SSE 规范，拼成 data: xxx\n\n 发给前端
            yield f"data: {text}\n\n"


@app.post("/ask")
def ask_question(request: ChatRequest):
    print(f"收到前端提问：{request.question}")
    # 👈 关键4：告诉前端，我要开始流式喷水了
    return StreamingResponse(generate_stream(request.question), media_type="text/event-stream")