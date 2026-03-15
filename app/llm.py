# -*- coding: utf-8 -*-
"""大模型调用封装，支持流式输出。默认兼容 OpenAI API，也可配置国内大模型（如通义、文心等 OpenAI 兼容端点）。"""
import os
from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI
from app.prompts import (
    PRODUCT_TO_DEV_SYSTEM,
    PRODUCT_TO_DEV_USER,
    DEV_TO_PRODUCT_SYSTEM,
    DEV_TO_PRODUCT_USER,
)

# 默认使用阿里云通义千问（DashScope 兼容 OpenAI 接口）
DASHSCOPE_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", ""),
    base_url=os.getenv("OPENAI_BASE_URL", DASHSCOPE_BASE),
)

MODEL = os.getenv("OPENAI_MODEL", "qwen3-235b-a22b-instruct-2507")

def stream_translate(direction: str, content: str):
    """
    按方向流式翻译。direction 为 'product_to_dev' 或 'dev_to_product'。
     yields 每个 chunk 的 content delta。
    """
    if not content or not content.strip():
        yield "请输入要翻译的内容。"
        return

    if direction == "product_to_dev":
        system = PRODUCT_TO_DEV_SYSTEM
        user = PRODUCT_TO_DEV_USER.format(content=content.strip())
    elif direction == "dev_to_product":
        system = DEV_TO_PRODUCT_SYSTEM
        user = DEV_TO_PRODUCT_USER.format(content=content.strip())
    else:
        yield f"不支持的翻译方向: {direction}"
        return

    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content
    except Exception as e:
        yield f"\n\n[调用大模型出错: {e}]"
