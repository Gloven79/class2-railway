import os
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from openai import OpenAI

app = FastAPI()

QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_CHAT_MODEL = "qwen-plus"   # 也可换成 deepseek-chat

api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    raise RuntimeError("没有读取到环境变量 DASHSCOPE_API_KEY")

client = OpenAI(api_key=api_key, base_url=QWEN_BASE_URL)

# 挂载静态文件目录
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("static/index.html", encoding="utf-8") as f:
        return f.read()

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_message = data.get("message", "")
    if not user_message:
        return {"reply": "请输入有效消息。"}

    try:
        completion = client.chat.completions.create(
            model=QWEN_CHAT_MODEL,
            messages=[
                {"role": "system", "content": "你是智能客服，请友好、简洁地回答用户问题。"},
                {"role": "user", "content": user_message}
            ],
            temperature=0.7,
        )
        reply = completion.choices[0].message.content
        return {"reply": reply}
    except Exception as e:
        return {"reply": f"调用模型出错：{str(e)}"}