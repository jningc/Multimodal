# 检索：加载 FAISS → 用问题搜最相似的 k 条
from langchain_community.vectorstores import FAISS

from chunker import PARK_GENERIC, PARK_SEP
from embedding import INDEX_DIR, TongyiVisionEmbeddings

# 进程内缓存，避免 tools / UI 每次提问都重新反序列化索引
_db = None


def load_db():
    """加载本地 FAISS。load_local 必须传入建库时同款 Embeddings，并允许反序列化。"""
    global _db
    if _db is None:
        _db = FAISS.load_local(
            str(INDEX_DIR),
            TongyiVisionEmbeddings(),
            allow_dangerous_deserialization=True,
        )
    return _db


def reload_db():
    """丢掉进程内缓存，下次 load_db 会重新读磁盘上的索引。

    只影响当前这个 Python 进程。另一个终端里正在跑的 app.py 仍要重启。
    """
    global _db
    _db = None


def park_filter(park: str):
    """生成按园区筛选的过滤器：只保留该园区的块和通用块。

    库里同时有上海、香港、东京的票价，不隔离就会拿香港的价格回答上海的问题。
    """

    def _keep(metadata: dict) -> bool:
        parks = metadata.get("parks") or PARK_GENERIC
        if parks == PARK_GENERIC:
            return True
        return park in parks.split(PARK_SEP)

    return _keep


def make_filter(park: str | None = None, modality: str | None = None):
    """组合园区与模态的过滤器。modality 取 text / image，None 表示不限。"""
    keep_park = park_filter(park) if park else None

    def _keep(metadata: dict) -> bool:
        is_image = bool(metadata.get("image_path"))
        if modality == "image" and not is_image:
            return False
        if modality == "text" and is_image:
            return False
        return keep_park(metadata) if keep_park else True

    return _keep


def search_with_score(
    query: str,
    k: int = 3,
    park: str | None = None,
    modality: str | None = None,
    fetch_k: int = 200,
):
    """检索并返回 (Document, 距离) 列表。距离越小越相似。

    park 非空时只在该园区和通用内容里检索。fetch_k 是过滤前的候选数，
    FAISS 先取 fetch_k 条再套过滤器，图片只占全库的极小部分，取小了会一张都筛不出来。
    """
    return load_db().similarity_search_with_score(
        query,
        k=k,
        filter=make_filter(park, modality),
        fetch_k=fetch_k,
    )


def search(query: str, k: int = 3, park: str | None = None, modality: str | None = None):
    """用问题检索最相似的 k 条。similarity_search 吃字符串，内部会调 embed_query。"""
    return [doc for doc, _score in search_with_score(query, k=k, park=park, modality=modality)]


if __name__ == "__main__":
    for question, park in [("门票怎么买", "上海迪士尼"), ("门票怎么买", None)]:
        print("=" * 100)
        print(f"问题: {question} | 园区: {park or '不限'}")
        for doc, score in search_with_score(question, k=3, park=park):
            if doc.metadata.get("image_path"):
                print(f"[图片] {doc.metadata.get('name')} | 距离 {score:.4f}")
                print(doc.metadata["image_path"])
            else:
                print(f"[文本] 园区 {doc.metadata.get('parks')} | 距离 {score:.4f}")
                print(doc.page_content[:200])
            print("-" * 100)
