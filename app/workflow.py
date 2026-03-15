# -*- coding: utf-8 -*-
"""
基于 LangGraph 的任务编排（全流程均在此文件）：

图结构：
  START
    └─► classify              —— 调大模型判断输入属于 product / dev / other
          ├─(product)─► translate_product  —— 拼装「产品→开发」提示词，存入 state["messages"]
          ├─(dev)─────► translate_dev      —— 拼装「开发→产品」提示词，存入 state["messages"]
          └─(other)───► fallback_node      —— 设置兜底标志
               └─► END

对外入口：
  stream_auto(content)
    1. graph.invoke(...) 运行图（仅做分类 + 提示词拼装，不调翻译 LLM）
    2. 根据 state["route"] 决定：
       - product_to_dev / dev_to_product：用 state["messages"] 流式调用大模型，yield 真实 token
       - fallback：直接 yield 兜底文案
"""
from typing import Generator, List, Dict, TypedDict

from langgraph.graph import StateGraph

try:
    from langgraph.graph import START, END
except ImportError:
    START = "__start__"
    END = "__end__"

from app.llm import client, MODEL
from app.prompts import (
    CLASSIFY_SYSTEM,
    CLASSIFY_USER,
    PRODUCT_TO_DEV_SYSTEM,
    PRODUCT_TO_DEV_USER,
    DEV_TO_PRODUCT_SYSTEM,
    DEV_TO_PRODUCT_USER,
)

# ──────────────────────────────────────────
# 兜底文案
# ──────────────────────────────────────────
FALLBACK_MESSAGE = """当前内容既不像产品需求描述，也不像开发/技术方案描述，无法自动选择翻译方向。

建议您：
- 若描述的是**功能、需求、用户价值**等，请手动选择「产品 → 开发」；
- 若描述的是**技术实现、架构、接口、性能**等，请手动选择「开发 → 产品」。"""


# ──────────────────────────────────────────
# LangGraph 状态
# ──────────────────────────────────────────
class TranslateState(TypedDict):
    """工作流状态。"""
    content: str
    classification: str            # "product" | "dev" | "other"
    route: str                     # "product_to_dev" | "dev_to_product" | "fallback"
    messages: List[Dict[str, str]] # 拼好的 [{"role":..,"content":..}]，供流式翻译使用


# ──────────────────────────────────────────
# 节点 1：分类
# ──────────────────────────────────────────
def _classify_node(state: TranslateState) -> dict:
    """调用大模型（非流式）判断输入属于 product / dev / other。"""
    content = (state.get("content") or "").strip()
    if not content:
        return {"classification": "other"}
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": CLASSIFY_SYSTEM},
                {"role": "user",   "content": CLASSIFY_USER.format(content=content)},
            ],
            stream=False,
        )
        text = (resp.choices[0].message.content or "").strip()
        if "产品" in text:
            return {"classification": "product"}
        if "开发" in text:
            return {"classification": "dev"}
        return {"classification": "other"}
    except Exception:
        return {"classification": "other"}


# ──────────────────────────────────────────
# 节点 2a：产品→开发（拼装提示词）
# ──────────────────────────────────────────
def _translate_product_node(state: TranslateState) -> dict:
    """
    产品→开发翻译节点：选对应提示词并拼装 messages 存入 state。
    实际流式 LLM 调用由 stream_auto 在图外完成，以保留真实流式体验。
    """
    content = (state.get("content") or "").strip()
    return {
        "route": "product_to_dev",
        "messages": [
            {"role": "system", "content": PRODUCT_TO_DEV_SYSTEM},
            {"role": "user",   "content": PRODUCT_TO_DEV_USER.format(content=content)},
        ],
    }


# ──────────────────────────────────────────
# 节点 2b：开发→产品（拼装提示词）
# ──────────────────────────────────────────
def _translate_dev_node(state: TranslateState) -> dict:
    """
    开发→产品翻译节点：选对应提示词并拼装 messages 存入 state。
    实际流式 LLM 调用由 stream_auto 在图外完成，以保留真实流式体验。
    """
    content = (state.get("content") or "").strip()
    return {
        "route": "dev_to_product",
        "messages": [
            {"role": "system", "content": DEV_TO_PRODUCT_SYSTEM},
            {"role": "user",   "content": DEV_TO_PRODUCT_USER.format(content=content)},
        ],
    }


# ──────────────────────────────────────────
# 节点 2c：兜底节点
# ──────────────────────────────────────────
def _fallback_node(state: TranslateState) -> dict:
    """输入内容无法识别，设置 fallback 路由，messages 为空。"""
    return {"route": "fallback", "messages": []}


# ──────────────────────────────────────────
# 条件边：分类结果 → 选翻译节点
# ──────────────────────────────────────────
def _route_after_classify(state: TranslateState) -> str:
    c = (state.get("classification") or "").lower()
    if c == "product":
        return "translate_product"
    if c == "dev":
        return "translate_dev"
    return "fallback_node"


# ──────────────────────────────────────────
# 构建图
# ──────────────────────────────────────────
def _build_graph():
    """
    START → classify → (条件边) → translate_product | translate_dev | fallback_node → END
    """
    wf = StateGraph(TranslateState)
    wf.add_node("classify",          _classify_node)
    wf.add_node("translate_product", _translate_product_node)
    wf.add_node("translate_dev",     _translate_dev_node)
    wf.add_node("fallback_node",     _fallback_node)
    wf.add_edge(START, "classify")
    wf.add_conditional_edges(
        "classify",
        _route_after_classify,
        ["translate_product", "translate_dev", "fallback_node"],
    )
    wf.add_edge("translate_product", END)
    wf.add_edge("translate_dev",     END)
    wf.add_edge("fallback_node",     END)
    return wf.compile()


_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = _build_graph()
    return _graph


# ──────────────────────────────────────────
# 对外入口：自动模式全流程
# ──────────────────────────────────────────
def stream_auto(content: str) -> Generator[str, None, None]:
    """
    自动模式完整流程：
      1. graph.invoke：classify → 路由节点（负责拼装提示词）→ state["messages"] 就绪
      2. 如果 route == "fallback"：直接 yield 兜底文案
         否则：用 state["messages"] 流式调用大模型，逐 token yield（真实流式输出）
    """
    graph = _get_graph()
    state = graph.invoke({
        "content":        content or "",
        "classification": "",
        "route":          "",
        "messages":       [],
    })

    route    = (state.get("route") or "fallback").lower()
    messages = state.get("messages") or []

    if route == "fallback" or not messages:
        yield FALLBACK_MESSAGE
        return

    # 真实流式调用：节点已拼好 messages，这里直接流式输出 token
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as e:
        yield f"\n\n[调用大模型出错: {e}]"
