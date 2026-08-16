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

from chunker import load_chunks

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
    图片在全库的相似度排名从两百名内掉到四百名外。摘要留给重排用。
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


def build_index(chunks=None, input_data=None):
    """用通义向量 + chunks 建 FAISS，并保存到本地。不传参时自行加载切块结果。"""
    if chunks is None:
        chunks = load_chunks()
    if input_data is None:
        input_data = to_input_data(chunks)

    # 1. 分批向量化（单次最多 20 条），再按原顺序拼回
    vectors = embed_all(input_data)

    # 2. docstore 文本：正文优先，图片用路径占位
    texts = [c.page_content or c.metadata["image_path"] for c in chunks]

    # metadata：把 None 改成 ""，方便 FAISS 序列化
    # 例：{"name": "门票", "image_path": None} → {"name": "门票", "image_path": ""}
    metadatas = []
    for c in chunks:
        clean = {}
        for key, value in c.metadata.items():  # key=字段名，value=字段值
            clean[key] = value if value is not None else ""
        metadatas.append(clean)

    # 3. 已有 (文本, 向量) → from_embeddings，不会再 embed 一遍
    db = FAISS.from_embeddings(
        list(zip(texts, vectors)), 
        TongyiVisionEmbeddings(),
        metadatas=metadatas,
    )

    # 4. 落盘
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    db.save_local(str(INDEX_DIR))
    print(f"已写入 FAISS: {INDEX_DIR}，共 {len(chunks)} 条")
    return db


if __name__ == "__main__":
    build_index()
