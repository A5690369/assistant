# -*- coding: utf-8 -*-
"""沟通翻译助手 API：支持产品↔开发双向翻译，流式输出。"""
import os
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.llm import stream_translate
from app.workflow import stream_auto

app = FastAPI(title="职能沟通翻译助手", description="产品↔开发 需求/技术 互译")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态页面（可选：把前端放在 static 目录）
STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class TranslateRequest(BaseModel):
    direction: str  # "product_to_dev" | "dev_to_product" | "auto"
    content: str


def _chunks_to_sse(gen):
    """把文本 chunk 生成器转为 SSE 格式。"""
    for chunk in gen:
        escaped = chunk.replace("\n", "\ndata: ")
        yield f"data: {escaped}\n\n"


def sse_stream(direction: str, content: str):
    """生成 SSE 流，便于前端 EventSource 或 fetch 流式读取。"""
    if direction == "auto":
        # 自动模式：全部由 workflow.stream_auto 完成（分类→路由→翻译/兜底）
        yield from _chunks_to_sse(stream_auto(content or ""))
    else:
        # 手动模式：直接调用翻译引擎
        yield from _chunks_to_sse(stream_translate(direction, content))


@app.post("/api/translate/stream")
def translate_stream(req: TranslateRequest):
    """流式翻译：支持 direction=auto 时先分类再翻译或兜底。"""
    return StreamingResponse(
        sse_stream(req.direction, req.content or ""),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/", response_class=HTMLResponse)
async def index():
    """根路径返回前端页面（内联 HTML），便于单机运行。"""
    return get_index_html()


def get_index_html() -> str:
    path = os.path.join(os.path.dirname(__file__), "..", "static", "index.html")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return "<p>请将 static/index.html 放在项目 static 目录下。</p>"
