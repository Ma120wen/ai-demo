import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url=os.getenv("ZHIPU_BASE_URL")
)

# 1. 准备我们自己的知识库（私有的）
knowledge_base = [
    "本店的镇店之宝是'神仙水'，主要成分是Pitera，适合油皮，价格是1540元。",
    "本店目前做活动，全场满1000减100，活动截止到本月底。",
    "敏感肌千万不要用含有酒精的护肤品，推荐使用'修护面霜'。"
]

print("1. 正在将知识库转为向量（Embedding）...")
# 注意：这里要用专门做向量的模型 embedding-2
response = client.embeddings.create(
    model="embedding-2",
    input=knowledge_base
)
# 提取出向量数据
doc_vectors = [data.embedding for data in response.data]


# 2. 定义一个算相似度的函数（纯数学计算，不懂也没关系，知道它是算距离的就行）
def cosine_similarity(v1, v2):
    v1, v2 = np.array(v1), np.array(v2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


# 3. 模拟用户提问
question = "你是谁？"
print(f"\n2. 用户提问：{question}")

# 把用户的问题也转成向量
q_response = client.embeddings.create(model="embedding-2", input=[question])
q_vector = q_response.data[0].embedding

# 4. 算相似度，找最匹配的资料
print("3. 正在计算相似度，检索知识库...")
scores = [cosine_similarity(q_vector, doc_vec) for doc_vec in doc_vectors]

# 获取最相似的一条（得分最高的索引）
best_match_index = np.argmax(scores)
best_doc = knowledge_base[best_match_index]

print(f"最匹配的知识库内容：【{best_doc}】")

# 5. 组装 Prompt，去问大模型
print("\n4. 拼装 Prompt，呼叫大模型...")
prompt = f"""
你是一个美妆客服。请根据以下参考资料回答用户问题。如果资料没有，就说不知道，不要瞎编。
参考资料：{best_doc}
用户问题：{question}
"""

# 注意：这里不带 stream，我们一次性看完
response = client.chat.completions.create(
    model="glm-4-flash",
    messages=[{"role": "user", "content": prompt}]
)

print("\n--- 大模型最终回答 ---")
print(response.choices[0].message.content)