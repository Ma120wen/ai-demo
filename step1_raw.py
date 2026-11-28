import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 加载环境变量（就是你 .env 里配的 Key）
load_dotenv()

# 2. 创建一个“客户端”。就像你在 Java 里创建了一个 HttpClient。
# 它需要知道智谱服务器的地址（base_url）和你的通行证（api_key）
client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url=os.getenv("ZHIPU_BASE_URL")
)

print("1. 程序开始，准备发请求了...")

# 3. 核心动作：发 POST 请求！
# 它本质上就是在向 https://open.bigmodel.cn/... 发送一个 JSON 数据包
response = client.chat.completions.create(
    model="glm-4-flash", # 用哪个模型
    messages=[
        {"role": "user", "content": "你好，请说一句欢迎词"} # 你发送的内容
    ]
)

print("2. 服务器返回数据了！")

# 4. 打印结果。response 是个对象，就像 Java 里的 JSONObject
# 真正的回答文字藏在 choices[0].message.content 里面
print("大模型回答：", response.choices[0].message.content)

print("3. 程序结束。")