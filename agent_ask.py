"""Function Calling 编排：模型选择 search / get_park_live，再生成客服话术。"""
import json
import os
from http import HTTPStatus
from pathlib import Path

from dashscope import Generation
from dotenv import load_dotenv

from park_live import get_park_live
from tools import DEFAULT_PARK, TOOLS, mentions_park, resolve_park, search

load_dotenv(Path(__file__).resolve().parent / ".env")

MODEL = "qwen-plus"
# 带进上下文的历史消息条数（user + assistant 各算一条）。
#    {"role": "user", "content": question},一条
# 留太多既涨 token 又容易让模型被早已结束的话题带偏
MAX_HISTORY_MESSAGES = 8
# 往轮答案在上下文里的替身，只保留「这一问已经答过」这个事实
ANSWERED_PLACEHOLDER = "（上一问已答复，内容不再重复；本轮结论一律以本轮检索结果为准）"
# 没调工具或模型把占位抄成回答时，给游客看的拒答话术
REFUSE_ANSWER = "根据现有资料无法回答"

SYSTEM_PROMPT = """你是园区客服助手。先用工具查库，再根据工具结果回答游客。
选工具规则：
- 政策、票价、规则、攻略、海报、示意图、价目表原图：调用 search。一次检索会同时返回文字和图片。
- 现在排多久、开没开、几点开门/关门：调用 get_park_live。不能用来查门票规则或海报。
- 既要开闭园/候时，又要门票或攻略说明：两个工具都调用。
园区规则：
- 知识库同时收录上海、香港、东京等多个迪士尼，各园区票价和规则完全不同，绝对不能互相套用。
- 游客点名了园区就把园区名填进 search 的 park 参数；没点名时不填，默认按上海迪士尼处理。
- 检索结果每条都标了「适用园区」，只能引用与游客所问园区一致或标为通用的资料。

多轮对话规则：
- 游客的追问常常省略主语，如上一句问了上海门票、这一句只说「那香港呢」，
  要结合上文补全成完整问题再调用工具，不要把残句原样丢给检索。
- 追问里出现新园区名时，把新园区填进 park 参数；没提园区就沿用上一轮在问的园区。
- 往轮对话只用来判断游客这句在问什么。所有票价、政策、数字必须来自本轮工具返回的内容，
  上文说过但本轮没检索到的一律不许再用，哪怕你记得那个数字。
- 历史里 assistant 那句「上一问已答复…」只是内部标记，绝对不能原样或改写后对游客说出来。
  本轮必须先调用工具；没查到或不必查时，只允许说「根据现有资料无法回答」。
- 工具结果开头标了「本次检索园区」，回答的园区必须与它一致。
  若本轮资料不足以回答，就说该园区资料不足，绝不能拿上一轮别的园区的内容顶上。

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


def _public_answer(raw: str) -> str:
    """把给游客看的正文从模型输出里清干净。

    占位只应出现在发给模型的历史里。模型未调工具时容易把它原样输出，
    网页又会把 data.answer 直接画进气泡，所以这里拦住。
    """
    text = (raw or "").strip()
    if not text or ANSWERED_PLACEHOLDER in text:   #(not text)  或  (ANSWERED_PLACEHOLDER in text)
        return REFUSE_ANSWER
    return text


def _run_tool(name: str, arguments: dict, park: str | None = None) -> tuple[str, list[dict], list[dict]]:
    """执行一个 tool，返回给模型的字符串、命中图片、命中上的 source。

    park 是本轮已定好的园区，不再由 search 自行推断。
    """
    if name == "search":
        return search(arguments.get("query") or "", park=park)
    if name == "get_park_live":
        return (
            get_park_live(arguments.get("attraction") or None),
            [],
            [{"type": "live", "name": "ThemeParks.wiki", "source": "ThemeParks.wiki"}],
        )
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


def _history_messages(history: list[dict] | None) -> list[dict]:
    """把往轮对话裁成模型可用的消息。

    往轮的问题原样保留，往轮的答案一律换成占位。原因是实测发现的一个坑：
    上一轮答了上海票价，这一轮问「有什么优惠吗」并已切到香港，
    模型仍会把上一轮答案里的上海数字照抄进来，还倒过来编造上海的来源。
    而模型理解一句追问只需要知道上一句问了什么，并不需要上一轮的完整答案，
    把答案留在上下文里只剩下串答这一个作用。
    """
    if not history:
        return []
    kept = []
    for turn in history[-MAX_HISTORY_MESSAGES:]:#留最后 8 个元素
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            kept.append({"role": "user", "content": content})
        elif role == "assistant":
            kept.append({"role": "assistant", "content": ANSWERED_PLACEHOLDER})
    return kept


def _effective_park(question: str, model_park: str, prev_park: str | None) -> str:
    """定本轮检索用哪个园区。

    模型点名的园区通常最准，但有个例外必须纠正：上文明明一直在聊香港，
    游客追问「有什么优惠吗」时模型仍会凭空填上默认园区，整轮答案就串到上海去。
    所以当模型填的正好是默认园区、而这句话里根本没出现园区词时，
    上一轮的园区比模型的猜测更可信。
    """
    said = mentions_park(question)
    if model_park:
        if model_park == DEFAULT_PARK and not said and prev_park:
            return prev_park
        return model_park
    if said:
        return resolve_park(question)
    return prev_park or DEFAULT_PARK


def ask(question: str, history: list[dict] | None = None, park: str | None = None) -> dict:
    """提问：Function Calling 选 tool → 执行检索 → 生成客服回答。

    history 为往轮对话 [{"role": "user"/"assistant", "content": ...}]，不传即单轮问答。
    park 为上一轮在问的园区，用作本轮检索的园区兜底。
    返回值里的 park 是本轮实际生效的园区，调用方把它回传下一轮即可延续话题。
    sources 沿用命中已有的 source 字段（原文件路径；实时接口为 ThemeParks.wiki），未调工具则为空。
    """
    if not question.strip():
        raise ValueError("question 不能为空")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *_history_messages(history),
        {"role": "user", "content": question.strip()},
    ]
    tools_called = []
    images = []
    sources = []
    seen_paths = set()
    seen_sources = set()
    park_used = ""

    resp = _call_model(messages) #获得大模型回答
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
            call_park = park
            if name == "search":
                call_park = _effective_park(question, arguments.get("park") or "", park)
                park_used = call_park
            tool_text, hits, hit_sources = _run_tool(name, arguments, park=call_park)
            for hit in hits:
                path = hit["path"]
                if path not in seen_paths:
                    seen_paths.add(path)
                    images.append(hit)
            for src in hit_sources:
                key = src.get("source") or src.get("name")
                if not key or key in seen_sources:
                    continue
                seen_sources.add(key)
                sources.append(src)
            messages.append({
                "role": "tool",
                "content": tool_text,
                "tool_call_id": call.get("id"),
            })
        resp = _call_model(messages)
        assistant = resp.output.choices[0].message
        messages.append(assistant)

    # 没调任何 tool 时模型可能靠训练记忆直接答，代码层一律拒答，不靠 prompt
    raw_answer = _content_of(assistant)
    answer = REFUSE_ANSWER if not tools_called else _public_answer(raw_answer)
    return {
        "question": question.strip(),
        "answer": answer,
        "tools_called": tools_called,
        "images": images,
        "sources": sources,
        # 没检索的轮次（纯实时查询或直接拒答）也要把园区传下去，话题才不会断
        "park": park_used or _effective_park(question, "", park),
    }


if __name__ == "__main__":
    history = []
    park = None
    for question in ["上海迪士尼门票多少钱", "那香港呢", "有什么优惠吗"]:
        result = ask(question, history=history, park=park)
        park = result["park"]
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"]},
        ]
        print("=" * 60)
        print("问题:", result["question"], "| 园区:", park or "不限")
        print("本次调用的 tool:", result["tools_called"])
        print("-" * 40)
        print(result["answer"])
        for img in result["images"]:
            print("图片:", img["name"], img["path"])
