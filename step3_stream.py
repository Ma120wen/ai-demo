# 解决 Windows 下 PyCharm 终端输出中文可能报错的问题
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 初始化流式模型（Key 与地址从 .env 读取，切勿写死在代码里）
llm = ChatOpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url=os.getenv("ZHIPU_BASE_URL"),
    model="glm-4-flash",
    streaming=True  # 👈 核心魔法：开启流式！
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的AI美妆助手。"),
    ("user", "{question}")
])

parser = StrOutputParser()
chain = prompt | llm | parser

print("开始流式输出（打字机效果）：\n")

try:
    # 使用 stream 方法流式消费
    for chunk in chain.stream({"question": "我脸上最近有点起皮，应该用什么护肤品？"}):
        print(chunk, end="", flush=True)
except Exception as e:
    print(f"\n发生错误: {e}")