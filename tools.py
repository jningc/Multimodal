"""园区客服工具：search 图文检索；get_park_live 查实时排队/开闭园。"""
from chunker import PARK_GENERIC, PARK_KEYWORDS, PARK_SEP, detect_parks
from park_live import get_park_live
from rerank import rerank
from retriever import search_with_score

# 先多取再按类型拆开，避免 top-k 被一种模态占满
FETCH_K = 12
TEXT_K = 3
IMAGE_K = 1
# 向量召回数量。重排只能在召回结果里挑，召回不足重排也救不回来
RECALL_K = 30
# 文本召回时，套园区过滤前先取多少条候选
TEXT_FETCH_K = 200
# 重排后保留的候选数
RERANK_TOP_N = 8
# 图片候选本来就少，重排窗口开小一点即可
IMAGE_RERANK_TOP_N = 3
# 图片只占全库的极小部分，向量排名容易被大量文本盖过。
# FAISS 是先取 fetch_k 条再套过滤器，这里把窗口开到全库，让重排来定夺
IMAGE_FETCH_K = 10000
# 重排相关性阈值。低于此值视为没查到，宁可回「资料不足」也不让模型拿噪音编答案
SCORE_THRESHOLD = 0.35
# 问题里没点名园区时的默认园区。本项目实时排队查的是上海，知识库却含全球园区，
# 不设默认就会拿香港票价回答上海问题
DEFAULT_PARK = "上海迪士尼"
# 问句专用的口语简称，「上海迪士尼」认成「上海」。
# 建索引时标注园区必须用全名，否则文档里一句「从上海出发」就会把整块误标成上海园区；
# 但游客只会说「香港的门票」「上海的呢」，问句短、指代明确，这里放宽到地名
PARK_ALIASES = {name.replace("迪士尼", ""): name for name in PARK_KEYWORDS}


def _is_image(doc) -> bool:
    """有本地图片路径的条目视为图片。"""
    return bool(doc.metadata.get("image_path"))


def _alias_parks(query: str) -> list[str]:
    """按口语简称认出问句里提到的园区，返回规范园区名。"""
    return sorted({full for alias, full in PARK_ALIASES.items() if alias in query})


def mentions_park(query: str) -> bool:
    """这句话本身有没有点名园区。

    多轮对话里用来区分「游客真的说了园区」和「模型自己填了个默认园区」。
    """
    return detect_parks(query) != PARK_GENERIC or bool(_alias_parks(query))


def resolve_park(query: str) -> str:
    """从问题里判断该查哪个园区。点名了就用点名的，没点名用默认园区。"""
    parks = detect_parks(query)
    if parks != PARK_GENERIC:
        # 一句话里同时问了多个园区时不做隔离，交给重排排序
        names = parks.split(PARK_SEP)
        return names[0] if len(names) == 1 else ""
    # 全名没匹配上，再按口语简称认一次，「香港的门票多少钱」才不会落到默认园区
    aliases = _alias_parks(query)
    if len(aliases) == 1:
        return aliases[0]
    return "" if aliases else DEFAULT_PARK


def build_query(query: str, park: str) -> str:
    """把园区名补进检索词。

    模型常把「给我看看邮轮的价目表原图」压缩成 query=价目表、park=迪士尼邮轮，
    主题词丢在参数里，重排只看 query 就会全部低于阈值。补回去分数能从 0 回到 0.8 以上。
    """
    if not park or park in query:
        return query
    return f"{park} {query}"


def _recall_and_rerank(query: str, park: str, modality: str, top_n: int):
    """按模态各自召回再重排，返回过了阈值的 [(Document, 分数)]。

    文本和图片分开走，否则五百多条文本会把仅有的几张图挤出重排窗口，问「价目表原图」也出不了图。
    """
    fetch_k = IMAGE_FETCH_K if modality == "image" else TEXT_FETCH_K
    search_query = build_query(query, park)
    scored = search_with_score(
        search_query, k=RECALL_K, park=park or None, modality=modality, fetch_k=fetch_k
    )
    docs = [doc for doc, _distance in scored]
    ranked = rerank(search_query, docs, top_n=top_n)
    return [(doc, score) for doc, score in ranked if score >= SCORE_THRESHOLD]


def retrieve_hits(query: str, text_k: int = TEXT_K, image_k: int = IMAGE_K, park: str | None = None):
    """向量召回 → 园区过滤 → 重排 → 阈值筛选，按模态各取 top-k。"""
    if park is None:
        park = resolve_park(query)

    texts = [
        {
            "type": "text",
            "name": doc.metadata.get("name") or "未知来源",
            "source": doc.metadata.get("source") or "",
            "parks": doc.metadata.get("parks") or PARK_GENERIC,
            "content": doc.page_content,
            "score": score,
        }
        for doc, score in _recall_and_rerank(query, park, "text", RERANK_TOP_N)[:text_k]
    ]
    images = [
        {
            "type": "image",
            "name": doc.metadata.get("name") or "未命名图片",
            "source": doc.metadata.get("source") or "",
            "path": doc.metadata["image_path"],
            "score": score,
        }
        for doc, score in _recall_and_rerank(query, park, "image", IMAGE_RERANK_TOP_N)[:image_k]
    ]
    return texts, images


def _source_of(hit: dict) -> dict:
    """从命中里抽出已有的 type / name / source，不再另造一份引用结构。"""
    return {
        "type": hit["type"],
        "name": hit["name"],
        "source": hit.get("source") or "",
    }


def search(query: str, text_k: int = TEXT_K, image_k: int = IMAGE_K, park: str | None = None):
    """图文统一检索：给模型的字符串 + 图片 hits + 命中上的 source。"""
    if park is None:
        park = resolve_park(query)
    texts, images = retrieve_hits(query, text_k=text_k, image_k=image_k, park=park)
    sources = [_source_of(hit) for hit in texts + images]
    scope = park or "不限园区"
    if not texts and not images:
        return f"未检索到{scope}的相关资料。", [], []

    # 开头点明本轮园区。多轮对话里模型能看到往轮答案，
    # 没有这个锚点它会顺手把上一个园区的数字接着往下答
    parts = [f"本次检索园区：{scope}。以下资料只适用于该园区，回答不得使用其他来源的数字。"]
    for i, hit in enumerate(texts, start=1):
        parts.append(
            f"[文本{i}] 来源：{hit['name']} | 适用园区：{hit['parks']}\n{hit['content']}"
        )
    for i, hit in enumerate(images, start=1):
        parts.append(f"[图片{i}] 名称：{hit['name']}\n路径：{hit['path']}")
    return "\n\n".join(parts), images, sources


# DashScope Function Calling 的 tools 定义
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "检索园区图文资料：政策、攻略、会员、退改、价目表数字，以及海报、示意图、价目表原图。"
                "游客问规则、价格、怎么买票、要图、出示价格表时使用。"
                "有图时结果里会带本地路径，供界面展示。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "检索用的问题，尽量保留游客原话里的主题词，例如「邮轮的价目表原图」"
                            "不要压缩成「价目表」，缺了主题词检索会查不到。"
                        ),
                    },
                    "park": {
                        "type": "string",
                        "description": (
                            "游客问的是哪个园区，用于隔离各园区不同的票价和规则。"
                            f"可选：{'、'.join(PARK_KEYWORDS)}。"
                            "只在游客明确说了园区、或上文正在聊某个园区时才填；"
                            "拿不准就留空交给系统判断，不要凭空填一个。"
                        ),
                        "enum": list(PARK_KEYWORDS),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_park_live",
            "description": (
                "查询上海迪士尼此刻的排队候时和今日开闭园时间，数据来自 ThemeParks.wiki。"
                "游客问现在排多久、开没开、几点关门时使用。不能用来查门票规则或海报。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "attraction": {
                        "type": "string",
                        "description": "项目名关键词，如创极速光轮。不填则返回今日开闭园和排队最长的若干项。",
                    }
                },
            },
        },
    },
]


if __name__ == "__main__":
    for question in ["上海迪士尼门票怎么买", "香港迪士尼门票多少钱", "迪士尼邮轮价格表"]:
        print("=" * 100)
        print(f"=== search: {question} | 园区: {resolve_park(question) or '不限'} ===")
        text, images, sources = search(question)
        print(text)
        print("图片 hits:", [img["name"] for img in images])
        print("来源:", [(s["name"], s["source"]) for s in sources])
    print("\n=== get_park_live ===")
    print(get_park_live("创极速光轮"))
