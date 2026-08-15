# 检索：加载 FAISS → 用问题搜最相似的 k 条
from langchain_community.vectorstores import FAISS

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


def search(query: str, k: int = 3):
    """用问题检索最相似的 k 条。similarity_search 吃字符串，内部会调 embed_query。"""
    return load_db().similarity_search(query, k=k)


if __name__ == "__main__":
    results = search("聚在一起说奇妙", k=3)
    for doc in results:
        if doc.metadata.get("image_path"):
            print(f"[图片] {doc.metadata.get('name')}")
            print(doc.metadata["image_path"])
        else:
            print(doc.page_content[:200])
        print(doc.metadata)
        print("-" * 100)
