# 取 parse_docx.py 的 docs 列表进行切分
# 用 langchain 的 RecursiveCharacterTextSplitter
# 对外导出 chunks：文本块 + 带 image_path 的图片项，供 embeding 单一入口使用
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from parse_docx import loader

# list[dict]
# {
#     "name": src.stem,
#     "source": str(src),
#     "md_path": str(md_path),
#     "content": md_path.read_text(encoding="utf-8"),
#     "image_path": ...,
# }


def chunker(docs: list[dict]) -> list[Document]:
    """文本文档递归切分；图片不切分，以带 image_path 的 Document 直接放入 chunks。"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""],
    )

    text_docs = [
        Document(
            page_content=doc["content"],
            metadata={
                "name": doc["name"],
                "source": doc["source"],
                "md_path": doc["md_path"],
                "image_path": doc["image_path"],
            },
        )
        for doc in docs
        if doc.get("content")
    ]
    chunks = text_splitter.split_documents(text_docs)

    # 图片 content 为空，但 image_path 有值，原样放进 chunks 给 embedding
    image_docs = [
        Document(
            page_content="",
            metadata={
                "name": doc["name"],
                "source": doc["source"],
                "md_path": doc["md_path"],
                "image_path": doc["image_path"],
            },
        )
        for doc in docs
        if doc.get("image_path")
    ]
    chunks.extend(image_docs)
    return chunks


docs = loader(parse=False)
chunks = chunker(docs)


if __name__ == "__main__":
    print(f"共 {len(chunks)} 个 chunk")
    for i, chunk in enumerate(chunks):
        print(f"\n--- chunk {i} | {chunk.metadata.get('name')} ---")
        if chunk.metadata.get("image_path"):
            print(f"[图片] {chunk.metadata['image_path']}")
        else:
            print(chunk.page_content[:200])
        print(f"metadata: {chunk.metadata}")
