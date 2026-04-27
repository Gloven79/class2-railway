import os
import numpy as np
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from openai import OpenAI

# ---------- 模型配置 ----------
# 阿里百炼 Embedding 模型
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBEDDING_MODEL = "text-embedding-v4"

# DeepSeek 大模型
DEEPSEEK_BASE_URL = "https://api.deepseek.com"   # 官方 base 地址
CHAT_MODEL = "deepseek-chat"                     # 对话模型

# 知识库与检索参数
KNOWLEDGE_FILE = Path("knowledge.txt")
TOP_K = 3

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------- 读取 API Key ----------
das_api_key = os.getenv("DASHSCOPE_API_KEY")
ds_api_key = os.getenv("DEEPSEEK_API_KEY")

if not das_api_key:
    raise RuntimeError("缺少环境变量 DASHSCOPE_API_KEY（用于 Embedding）")
if not ds_api_key:
    raise RuntimeError("缺少环境变量 DEEPSEEK_API_KEY（用于对话）")

# 创建两个客户端：一个用于 Embedding，一个用于对话
embedding_client = OpenAI(api_key=das_api_key, base_url=DASHSCOPE_BASE_URL)
chat_client = OpenAI(api_key=ds_api_key, base_url=DEEPSEEK_BASE_URL)

# ---------- 知识库加载与向量生成（启动时执行一次） ----------
def load_knowledge():
    text = KNOWLEDGE_FILE.read_text(encoding="utf-8")
    chunks = []
    for block in text.split("\n\n"):
        chunk = block.strip()
        if chunk:
            chunks.append(chunk)
    return chunks

def get_embeddings(texts):
    response = embedding_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]

def cosine_similarity(vec_a, vec_b):
    a = np.array(vec_a)
    b = np.array(vec_b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("正在加载知识库...")
chunks = load_knowledge()
print(f"知识库片段数量：{len(chunks)}")
print("正在生成知识库向量（阿里 Embedding）...")
chunk_vectors = get_embeddings(chunks)
print(f"向量生成完成，维度：{len(chunk_vectors[0])}")

# ---------- 检索函数 ----------
def search_knowledge(query):
    query_vector = get_embeddings([query])[0]
    scored = []
    for chunk, vec in zip(chunks, chunk_vectors):
        score = cosine_similarity(query_vector, vec)
        scored.append((float(score), chunk))
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:TOP_K]

# ---------- 使用 DeepSeek 生成回答 ----------
def generate_answer(query, search_results):
    # 拼接上下文
    context_parts = []
    for idx, (score, chunk) in enumerate(search_results, 1):
        context_parts.append(f"[资料{idx}，相似度 {score:.4f}]\n{chunk}")
    context = "\n\n".join(context_parts)

    system_prompt = (
        "你是企业智能客服。你必须根据企业知识库资料回答用户问题。"
        "如果资料中没有答案，请说明‘知识库中暂未找到相关信息，需要人工客服进一步处理’。"
        "回答要礼貌、简洁、专业，不要编造资料中没有的信息。"
    )
    user_prompt = f"企业知识库资料：\n{context}\n\n用户问题：{query}"

    # 调用 DeepSeek 模型
    completion = chat_client.chat.completions.create(
        model=CHAT_MODEL,          # deepseek-chat
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return completion.choices[0].message.content

# ---------- 路由 ----------
@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("static/index.html", encoding="utf-8") as f:
        return f.read()

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_message = data.get("message", "")
    if not user_message.strip():
        return {"reply": "请输入有效消息。"}

    try:
        # 1. 阿里 Embedding 检索相关知识
        top_results = search_knowledge(user_message)
        # 2. DeepSeek 生成回答
        reply = generate_answer(user_message, top_results)
        return {"reply": reply}
    except Exception as e:
        return {"reply": f"服务出错：{str(e)}"}