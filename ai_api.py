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


# 👇 生成器函数：不断 yield
def generate_stream(question: str):
    # 告诉智谱：我要流式
    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=[{"role": "user", "content": question}],
        stream=True
    )

    for chunk in response:
        text = chunk.choices[0].delta.content
        if text:
            # 按照 SSE 格式发送：data: 文本 \n\n
            yield f"data: {text}\n\n"


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    # 把生成器丢给 StreamingResponse，告诉前端是流
    return StreamingResponse(generate_stream(request.question), media_type="text/event-stream")