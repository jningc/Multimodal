"""Function Calling 编排：模型选择 search / get_park_live，再生成客服话术。"""
import json
import os
from http import HTTPStatus
from pathlib import Path

from dashscope import Generation
from dotenv import load_dotenv

from park_live import get_park_live
from tools import TOOLS, search

load_dotenv(Path(__file__).resolve().parent / ".env")

MODEL = "qwen-plus"

SYSTEM_PROMPT = """你是园区客服助手。先用工具查库，再根据工具结果回答游客。
选工具规则：
- 政策、票价、规则、攻略、海报、示意图、价目表原图：调用 search。一次检索会同时返回文字和图片。
- 现在排多久、开没开、几点开门/关门：调用 get_park_live。不能用来查门票规则或海报。
- 既要开闭园/候时，又要门票或攻略说明：两个工具都调用。
园区规则：
- 知识库同时收录上海、香港、东京等多个迪士尼，各园区票价和规则完全不同，绝对不能互相套用。
- 游客点名了园区就把园区名填进 search 的 park 参数；没点名时不填，默认按上海迪士尼处理。
- 检索结果每条都标了「适用园区」，只能引用与游客所问园区一致或标为通用的资料。

回答规则：
1. 只使用工具返回的信息，不要编造。
2. 资料不足时明确说「根据现有资料无法回答」，不要拿其他园区的数字凑答案。
3. 用口语化客服话术；若有图片，在文字里点明图片名称。
   全程禁止出现任何表情符号或装饰性图标，包括但不限于对勾、图钉、星标一类的符号，
   列表一律用「- 」开头，不要在行首放符号。
4. 回答末尾列出引用来源：文本写文件名，图片写图片名，实时排队/开闭园写 ThemeParks.wiki。
5. 引用的资料若来自其他园区，必须说明这是哪个园区的信息，不得直接当作游客所问园区的答案。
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
    if name == "search":
        return search(arguments.get("query") or "", park=arguments.get("park") or None)
    if name == "get_park_live":
        return get_park_live(arguments.get("attraction") or None), []
    raise ValueError(f"未知 tool: {name}")

#tools=TOOLS 的意思是：
# 模型，下面这两个名字你可以「点名」——search、get_park_live。
# 点名时请按 JSON schema 填参数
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
    result = ask("今天乐园开门吗，顺便介绍一下门票 ")
    print("问题:", result["question"])
    print("本次调用的 tool:", result["tools_called"])
    print("-" * 40)
    print(result["answer"])
    for img in result["images"]:
        print("图片:", img["name"], img["path"])
