import os
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI
from pydantic import BaseModel

load_dotenv()
client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url=os.getenv("ZHIPU_BASE_URL")
)

# 1. 实例化一个 FastAPI 应用（相当于 SpringBoot 的 Application）
app = FastAPI()


# 2. 定义前端传过来的数据格式（相当于 Java 里的 DTO 实体类）
# 要求前端必须传一个包含 question 字段的 JSON
class ChatRequest(BaseModel):
    question: str


# 3. 定义一个 POST 接口，路径是 /ask（相当于 @PostMapping("/ask")）
@app.post("/ask")
def ask_question(request: ChatRequest):
    print(f"收到前端提问：{request.question}")

    # 4. 拿着前端的问题，去调大模型
    response = client.chat.completions.create(
        model="glm-4-flash",
        messages=[{"role": "user", "content": request.question}]
    )

    # 5. 把结果返回给前端
    return {"answer": response.choices[0].message.content}