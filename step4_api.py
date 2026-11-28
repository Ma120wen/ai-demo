import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import os
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

app = FastAPI(title="AI美妆助手接口")

load_dotenv()

# 初始化大模型（开启流式）
llm = ChatOpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url=os.getenv("ZHIPU_BASE_URL"),
    model="glm-4-flash",
    streaming=True
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的AI美妆助手。"),
    ("user", "{question}")
])
parser = StrOutputParser()
chain = prompt | llm | parser

# 定义接收前端请求的数据格式
class ChatRequest(BaseModel):
    question: str

# 定义 SSE 生成器（核心！）
def generate_stream(question: str):
    # 调用 LangChain 的流式方法
    for chunk in chain.stream({"question": question}):
        # 按照 SSE 规范，数据必须以 "data: " 开头，以 "\n\n" 结尾
        yield f"data: {chunk}\n\n"

# 暴露 POST 接口
@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    # 返回流式响应，媒体类型必须是 text/event-stream
    return StreamingResponse(
        generate_stream(request.question),
        media_type="text/event-stream"
    )