'''
流程：chunker 切分 → 通义多模态 embedding → 本地 FAISS 建库
'''
import os
from http import HTTPStatus
from pathlib import Path

import dashscope
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from chunker import chunker, load_chunks
from parse_docx import collect_input_files, loader

load_dotenv(Path(__file__).resolve().parent / ".env")
# 百炼默认入口（sk- Key 用这个地址）
dashscope.base_http_api_url = "https://dashscope.aliyuncs.com/api/v1"

MODEL = "tongyi-embedding-vision-plus-2026-03-06"
INDEX_DIR = Path(__file__).resolve().parent / "output" / "faiss_index"
# 通义多模态 embedding 单次 contents 上限
BATCH_SIZE = 20

def to_input_data(chunks):
    """组装 API 入参（与 chunks 顺序一一对应）。

    文本：只传 text
    图片：text(文件名) + image 融合，否则纯图向量和文本 query 对不齐，检索排不到图
    这里只用短图片名，试过把 OCR 摘要一起喂进去，融合向量反而被表格文本带偏，
    图片在全库的相似度排名从两百名内掉到四百名外。摘要写在 page_content，留给重排用。
    做成函数而不是模块级变量，import 本模块时才不会触发一次全量解析切块。
    """
    input_data = []
    for c in chunks:
        if c.metadata.get("image_path"):
            input_data.append({
                "text": c.metadata.get("name") or "",
                "image": c.metadata["image_path"],
            })
        else:
            input_data.append({"text": c.page_content})
    return input_data


def embeding(data):
    """调用通义多模态 embedding，返回原始响应。"""
    return dashscope.MultiModalEmbedding.call(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        model=MODEL,
        input=data,
        dimension=1152,
    )
'''
{"status_code": 200, 
"request_id": "edd76cee-b6ff-9d7d-b486-3652e5836a45", 
"code": "", 
"message": "", 
"output": 
    {"embeddings": 
        [{"embedding": [-0.  -0.040863037109375], "index": 0, "type": "text"}]
        }, 
"usage": 
    {"input_tokens": 335, 
    "input_tokens_details": {"image_tokens": 0, "text_tokens": 335}, 
     "output_tokens": 1, 
    "total_tokens": 336}} 
'''
def vectors_of(resp):
    """从响应中按 index 取出向量列表。"""
    if resp.status_code != HTTPStatus.OK:
        raise RuntimeError(resp)

    # 按 index 排序，保证与入参顺序一致，再只取 embedding 字段
    rows = resp.output["embeddings"]
    rows = sorted(rows, key=lambda row: row["index"])
    vectors = [row["embedding"] for row in rows]
    return vectors


def embed_all(data):
    """按 BATCH_SIZE 分批调用，拼回与 data 同序的向量列表。"""
    vectors = []
    total = len(data)
    for start in range(0, total, BATCH_SIZE):
        batch = data[start:start + BATCH_SIZE]
        print(f"向量化 {start + 1}-{start + len(batch)}/{total}")
        vectors.extend(vectors_of(embeding(batch)))
    return vectors


class TongyiVisionEmbeddings(Embeddings):
    """
    LangChain Embeddings 适配器。
    建库用已算好的向量（from_embeddings）；检索时用此类把 query 编成向量。
    """

    def embed_documents(self, texts):
        # 逐条文本调用通义，收集向量
        vectors = []
        for text in texts:
            resp = embeding([{"text": text}])
            vector = vectors_of(resp)[0]
            vectors.append(vector)
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def _texts_and_metas(chunks):
    """docstore 文本和可序列化的 metadata，全量/增量共用。"""
    texts = [c.page_content for c in chunks]
    # None 改成 ""，方便 FAISS 序列化
    # 例：{"name": "门票", "image_path": None} → {"name": "门票", "image_path": ""}
    metadatas = []
    for c in chunks:
        clean = {}
        for key, value in c.metadata.items():
            clean[key] = value if value is not None else ""
        metadatas.append(clean)
    return texts, metadatas


def _resolve_source(source: str) -> str:
    """把 source 收成绝对路径，避免相对路径和绝对路径被当成两份文件。"""
    if not source:
        return ""
    return str(Path(source).resolve())


def _existing_sources(db) -> set[str]:
    """已在索引里的原始文件路径。"""
    sources = set()
    for doc in db.docstore._dict.values():
        src = _resolve_source((doc.metadata or {}).get("source") or "")
        if src:
            sources.add(src)
    return sources


def _invalidate_retriever_cache():
    """建库后清掉本进程的检索缓存。延迟 import，避免和 retriever 循环导入。"""
    import retriever

    retriever.reload_db()


def _load_docs_for_add(file_path: str | Path) -> list:
    """按文件加载 docs：已有 markdown 就不跑 MinerU，没有才解析。"""
    docs = []
    for src in collect_input_files(file_path):
        try:
            docs.extend(loader(src, parse=False))
        except FileNotFoundError:
            docs.extend(loader(src, parse=True))
    return docs


def build_index(chunks=None, input_data=None):
    """用通义向量 + chunks 建 FAISS，并保存到本地。不传参时自行加载切块结果。"""
    if chunks is None:
        chunks = load_chunks()
    if input_data is None:
        input_data = to_input_data(chunks)

    # 1. 分批向量化（单次最多 20 条），再按原顺序拼回
    vectors = embed_all(input_data)

    # 2. docstore 文本 + metadata
    texts, metadatas = _texts_and_metas(chunks)

    # 3. 已有 (文本, 向量) → from_embeddings，不会再 embed 一遍
    db = FAISS.from_embeddings(
        list(zip(texts, vectors)),
        TongyiVisionEmbeddings(),
        metadatas=metadatas,
    )

    # 4. 落盘
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    db.save_local(str(INDEX_DIR))
    _invalidate_retriever_cache()
    print(f"已写入 FAISS: {INDEX_DIR}，共 {len(chunks)} 条")
    return db


def add_to_index(file_path: str | Path):
    """把新文件追加进已有 FAISS。旧文档内容没变时用，不要拿来更新已改过的文件。"""
    if not (INDEX_DIR / "index.faiss").exists():
        raise FileNotFoundError(
            f"向量索引不存在: {INDEX_DIR}，请先执行 python embedding.py 全量建库"
        )

    docs = _load_docs_for_add(file_path)
    if not docs:
        print("没有找到可入库的文档或图片")
        return None

    chunks = chunker(docs)
    db = FAISS.load_local(
        str(INDEX_DIR),
        TongyiVisionEmbeddings(),
        allow_dangerous_deserialization=True,
    )
    already = _existing_sources(db)
    new_chunks = [
        c
        for c in chunks
        if _resolve_source(c.metadata.get("source") or "") not in already
    ]
    skipped = len(chunks) - len(new_chunks)
    if skipped:
        print(f"跳过已在索引中的 {skipped} 个块")
    if not new_chunks:
        print("这些文件已经在索引里，没有新增")
        return db

    vectors = embed_all(to_input_data(new_chunks))
    texts, metadatas = _texts_and_metas(new_chunks)
    # 必须用已算好的向量追加；add_documents 只会走文本 embedding，图片对不齐
    db.add_embeddings(list(zip(texts, vectors)), metadatas=metadatas)
    db.save_local(str(INDEX_DIR))
    _invalidate_retriever_cache()
    print(f"增量写入 {len(new_chunks)} 条，索引现有 {db.index.ntotal} 条")
    return db


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="切块并写入 FAISS 索引")
    parser.add_argument(
        "--add",
        metavar="路径",
        help="只把该文件或目录增量写入已有索引；不传则全量重建",
    )
    args = parser.parse_args()
    if args.add:
        add_to_index(args.add)
    else:
        build_index()
