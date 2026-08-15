"""园区客服工具：search_text 查政策文本，search_image 查海报/示意图。"""
from retriever import search

# 先多取再按类型过滤，避免 top-k 被另一种模态占满
FETCH_K = 12


def _is_image(doc) -> bool:
    """有本地图片路径的条目视为图片。"""
    return bool(doc.metadata.get("image_path"))


def retrieve_text(query: str, k: int = 3) -> list[dict]:
    """检索文本块，返回 name / source / content。"""
    docs = [doc for doc in search(query, k=FETCH_K) if not _is_image(doc)][:k]
    hits = []
    for doc in docs:
        hits.append({
            "type": "text",
            "name": doc.metadata.get("name") or "未知来源",
            "source": doc.metadata.get("source") or "",
            "content": doc.page_content,
        })
    return hits


def retrieve_image(query: str, k: int = 1) -> list[dict]:
    """检索图片，返回 name / path。"""
    docs = [doc for doc in search(query, k=FETCH_K) if _is_image(doc)][:k]
    hits = []
    for doc in docs:
        hits.append({
            "type": "image",
            "name": doc.metadata.get("name") or "未命名图片",
            "source": doc.metadata.get("source") or "",
            "path": doc.metadata["image_path"],
        })
    return hits


def search_text(query: str, k: int = 3) -> str:
    """检索政策/攻略等文本，返回给模型的参考资料字符串。"""
    hits = retrieve_text(query, k=k)
    if not hits:
        return "未检索到相关文本。"
    parts = []
    for i, hit in enumerate(hits, start=1):
        parts.append(f"[{i}] 来源：{hit['name']}\n{hit['content']}")
    return "\n\n".join(parts)


def search_image(query: str, k: int = 1) -> str:
    """检索本地海报/示意图，返回名称与路径，供模型引用、UI 出图。"""
    hits = retrieve_image(query, k=k)
    if not hits:
        return "未检索到相关图片。"
    parts = []
    for i, hit in enumerate(hits, start=1):
        parts.append(f"[{i}] 名称：{hit['name']}\n路径：{hit['path']}")
    return "\n\n".join(parts)


# DashScope Function Calling 的 tools 定义
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "检索园区政策、票价、攻略、会员制度等文字资料。游客问规则、价格、怎么买票、退改时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索用的问题或关键词",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_image",
            "description": "检索园区海报、示意图、宣传图。游客说要图、海报、宣传物料、看看长什么样时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索用的图片主题或关键词，如万圣节、聚在一起说奇妙",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


if __name__ == "__main__":
    print("=== search_text ===")
    print(search_text("老人票怎么买"))
    print("\n=== search_image ===")
    print(search_image("万圣节海报"))
