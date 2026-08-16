"""检索重排：用 gte-rerank 对向量召回的候选做精排。

向量检索靠的是语义相近，分不清「上海成人票449元」和「香港成人票399元」谁更该排前面；
重排模型直接对 (问题, 文档) 打分，能把跑偏的候选压下去。
"""
import os
from http import HTTPStatus
from pathlib import Path

from dashscope import TextReRank
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

MODEL = "gte-rerank-v2"
# 单次送进重排的文档上限
MAX_DOCUMENTS = 100


def doc_text(doc) -> str:
    """取出用于重排打分的文本。图片块正文是路径，改用图片名和 OCR 摘要才有语义。"""
    if doc.metadata.get("image_path"):
        name = doc.metadata.get("name") or "未命名图片"
        return f"图片：{doc.metadata.get('summary') or name}"
    return doc.page_content


def rerank(query: str, docs: list, top_n: int) -> list[tuple]:
    """对候选文档重排，返回 [(Document, 相关性分数)]，分数高的在前。"""
    if not docs:
        return []

    candidates = docs[:MAX_DOCUMENTS]
    resp = TextReRank.call(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        model=MODEL,
        query=query,
        documents=[doc_text(doc) for doc in candidates],
        top_n=min(top_n, len(candidates)),
        return_documents=False,
    )
    if resp.status_code != HTTPStatus.OK:
        raise RuntimeError(resp)

    return [
        (candidates[row["index"]], row["relevance_score"])
        for row in resp.output["results"]
    ]


if __name__ == "__main__":
    from retriever import search

    question = "上海迪士尼门票怎么买"
    docs = search(question, k=10)
    for doc, score in rerank(question, docs, top_n=5):
        print(f"{score:.4f} | {doc.metadata.get('parks')} | {doc.metadata.get('name')}")
        print(doc.page_content[:120].replace("\n", " "))
        print("-" * 100)
