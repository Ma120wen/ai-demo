import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import os
import numpy as np
from dotenv import load_dotenv  # 👈 引入读取环境变量的工具
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 👇 加载 .env 文件里的配置
load_dotenv()

# 👇 从环境变量中读取，代码里再也不出现明文的 Key 了！
api_key = os.getenv("ZHIPU_API_KEY")
base_url = os.getenv("ZHIPU_BASE_URL")

# 初始化模型（对话 + 向量化）
llm = ChatOpenAI(api_key=api_key, base_url=base_url, model="glm-4-flash")
embeddings = OpenAIEmbeddings(api_key=api_key, base_url=base_url, model="embedding-2")

# ======== 下面保持不变 ========
knowledge_base = [
    "雅诗兰黛小棕瓶：主打夜间修护和抗老，适合干性和混干性皮肤。",
    "兰蔻小黑瓶：主打维稳和肌底修护，适合油性和混油性皮肤。",
    "科颜氏高保湿面霜：主打强效补水和锁水，适合极干性皮肤或秋冬使用。",
    "SK-II 神仙水：含有 Pitera 成分，适合油皮调节水油平衡，敏感肌慎用。"
]

print("正在将知识库转换为向量...")
doc_vectors = embeddings.embed_documents(knowledge_base)

def cosine_similarity(v1, v2):
    v1, v2 = np.array(v1), np.array(v2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

def retrieve_context(query: str, top_k: int = 2) -> str:
    query_vector = embeddings.embed_query(query)
    scores = [cosine_similarity(query_vector, doc_vec) for doc_vec in doc_vectors]
    top_indices = np.argsort(scores)[::-1][:top_k]
    context = "\n".join([knowledge_base[i] for i in top_indices])
    return context

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的AI美妆助手。请严格根据以下提供的参考资料回答用户问题。如果资料中没有，请说不知道，不要瞎编。\n\n参考资料：\n{context}"),
    ("user", "{question}")
])
chain = prompt | llm | StrOutputParser()

question = "我是大油皮，推荐用什么护肤品？"
print(f"\n用户提问：{question}")

print("\n[1. 正在检索知识库...]")
context = retrieve_context(question)
print(f"匹配到的参考资料：\n{context}")

print("\n[2. 大模型正在生成回答...]")
response = chain.invoke({"context": context, "question": question})
print(f"\nAI回答：\n{response}")