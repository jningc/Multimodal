"""Function Calling 编排：模型选择 search_text / search_image，再生成客服话术。"""
import json
import os
from http import HTTPStatus
from pathlib import Path

from dashscope import Generation
from dotenv import load_dotenv

from tools import TOOLS, retrieve_image, search_text

load_dotenv(Path(__file__).resolve().parent / ".env")

MODEL = "qwen-plus"

SYSTEM_PROMPT = """你是园区客服助手。先用工具查库，再根据工具结果回答游客。
选工具规则：
- 政策、票价、规则、攻略、会员、退改等文字问题：调用 search_text
- 要海报、示意图、宣传图、看看长什么样：调用 search_image
- 既要说明又要图时，可以两个工具都调用
回答规则：
1. 只使用工具返回的信息，不要编造。
2. 资料不足时明确说「根据现有资料无法回答」。
3. 用口语化客服话术，不要使用表情符号；若有图片，在文字里点明图片名称。
4. 回答末尾列出引用来源（文本写文件名，图片写图片名）。
"""


def _tool_calls_of(msg) -> list:
    """取出本轮模型要求调用的 tool_calls。"""
    return msg.get("tool_calls") or []


def _content_of(msg) -> str:
    """取出最终自然语言回答。"""
    content = msg.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict):
            return first.get("text") or ""
        return str(first)
    return content or ""


def _run_tool(name: str, arguments: dict) -> tuple[str, list[dict]]:
    """执行一个 tool，返回给模型的字符串，以及本次命中的图片。"""
    query = arguments.get("query") or ""
    if name == "search_text":
        return search_text(query), []
    if name == "search_image":
        hits = retrieve_image(query)
        if not hits:
            return "未检索到相关图片。", []
        parts = []
        for i, hit in enumerate(hits, start=1):
            parts.append(f"[{i}] 名称：{hit['name']}\n路径：{hit['path']}")
        return "\n\n".join(parts), hits
    raise ValueError(f"未知 tool: {name}")


def _call_model(messages: list) -> object:
    """带 tools 调用通义，返回原始响应。"""
    resp = Generation.call(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        result_format="message",
        parallel_tool_calls=True,
    )
    if resp.status_code != HTTPStatus.OK:
        raise RuntimeError(resp)
    return resp


def ask(question: str) -> dict:
    """提问：Function Calling 选 tool → 执行检索 → 生成客服回答。"""
    if not question.strip():
        raise ValueError("question 不能为空")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    tools_called = []
    images = []
    seen_paths = set()

    resp = _call_model(messages)
    assistant = resp.output.choices[0].message
    messages.append(assistant)

    # 模型可能连续要 tool；每轮把本轮全部 tool_calls 执行完再回传
    rounds = 0
    while _tool_calls_of(assistant) and rounds < 3:
        rounds += 1
        for call in _tool_calls_of(assistant):
            func = call["function"]
            name = func["name"]
            raw_args = func.get("arguments") or "{}"
            arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            tools_called.append(name)
            tool_text, hits = _run_tool(name, arguments)
            for hit in hits:
                path = hit["path"]
                if path not in seen_paths:
                    seen_paths.add(path)
                    images.append(hit)
            messages.append({
                "role": "tool",
                "content": tool_text,
                "tool_call_id": call.get("id"),
            })
        resp = _call_model(messages)
        assistant = resp.output.choices[0].message
        messages.append(assistant)

    return {
        "question": question.strip(),
        "answer": _content_of(assistant),
        "tools_called": tools_called,
        "images": images,
    }


if __name__ == "__main__":
    result = ask("给我看看万圣节的海报")
    print("问题:", result["question"])
    print("本次调用的 tool:", result["tools_called"])
    print("-" * 40)
    print(result["answer"])
    for img in result["images"]:
        print("图片:", img["name"], img["path"])
