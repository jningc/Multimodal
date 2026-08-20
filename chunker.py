# 取 parse_docx.py 的 docs 列表进行切分
# 按 markdown 标题结构切分，块内注入「文档名 + 章节路径 + 园区」上下文
# 对外导出 load_chunks()：文本块 + 带 image_path 的图片项，供 embedding 单一入口使用
import re

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from parse_docx import loader

# list[dict]
# {
#     "name": src.stem,
#     "source": str(src),
#     "md_path": str(md_path),
#     "content": md_path.read_text(encoding="utf-8"),
#     "image_path": ...,
# }

# 标题切完后，单块仍超长时的二次切分参数
CHUNK_SIZE = 700
CHUNK_OVERLAP = 80
# 章节短于此长度就与相邻章节合并。目录页那种只有标题没有正文的块，
# 检索命中了也提供不了信息，反而挤掉真正有内容的候选
MIN_SECTION_CHARS = 200
# 图片摘要长度。只靠文件名「迪士尼邮轮价格1」语义太薄，向量和重排都排不上去，
# 补一段 OCR 正文当摘要，问「价目表原图」才检索得到
IMAGE_SUMMARY_CHARS = 200

# 园区关键词 -> 规范园区名。库里上海/香港/东京的票价规则完全不同，
# 不标园区会导致「问上海答香港」，所以按块识别而不是按文件识别
PARK_KEYWORDS = {
    "上海迪士尼": ["上海迪士尼", "上海迪斯尼", "上海度假区"],
    "香港迪士尼": ["香港迪士尼", "香港迪斯尼"],
    "东京迪士尼": ["东京迪士尼", "东京迪斯尼", "东京海洋"],
    "巴黎迪士尼": ["巴黎迪士尼"],
    "加州迪士尼": ["加州迪士尼", "洛杉矶迪士尼", "加州冒险"],
    "奥兰多迪士尼": ["奥兰多", "华特迪士尼世界", "沃尔特迪士尼世界"],
    "迪士尼邮轮": ["邮轮"],
}
# 块里检测不到任何园区时的标记，检索时视为各园区通用
PARK_GENERIC = "通用"
# 一块命中多个园区时的连接符，检索侧用子串匹配
PARK_SEP = "|"
# 命中这么多园区就当成全球对比内容，标为通用，避免被单园区过滤掉
PARK_GENERIC_THRESHOLD = 3

_TABLE_RE = re.compile(r"<table>.*?</table>", re.S)
_ROW_RE = re.compile(r"<tr>(.*?)</tr>", re.S)
_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S)
_TAG_RE = re.compile(r"<[^>]+>")
# 独占一行的加粗文字，MinerU 常用它表示章节标题
_BOLD_LINE_RE = re.compile(r"^[ \t]*\*\*(.+?)\*\*[ \t]*$", re.M)
# 「一、」「（二）」这类中文序号视为二级标题
_CN_NUM_RE = re.compile(r"^[（(]?[一二三四五六七八九十]+[）)、\.]")
# 「1.」「（2）」这类阿拉伯序号视为三级标题
_AR_NUM_RE = re.compile(r"^[（(]?\d+[）)、\.]")


def _table_to_markdown(match: re.Match) -> str:
    """把 MinerU 输出的 HTML 表格转成 markdown 表格。

    原始的 <table><tr><td rowspan=1 ...> 直接进向量库会被切成无意义的标签碎片，
    转成一行一记录后，「成人票 399元 292元」这样的价格行才检索得到。
    """
    rows = []
    for row_html in _ROW_RE.findall(match.group(0)):
        cells = [_TAG_RE.sub("", cell).strip() for cell in _CELL_RE.findall(row_html)]
        cells = [cell.replace("\n", " ") for cell in cells]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    if not rows:
        return ""
    # 补一行分隔线，让它成为合法 markdown 表格
    col_count = rows[0].count("|") - 1
    separator = "|" + "---|" * col_count
    return "\n".join([rows[0], separator, *rows[1:]])


def _heading_level(title: str) -> str:
    """按序号形式判断加粗标题该转成几级标题。"""
    if _CN_NUM_RE.match(title):
        return "##"
    if _AR_NUM_RE.match(title):
        return "###"
    return "##"


def normalize_markdown(text: str) -> str:
    """统一 markdown 结构：HTML 表格转 markdown，加粗行转标题。

    库里两种文档风格并存：攻略类用 ## 标题，票务类用 **一、门票价格** 加粗，
    不统一就没法按标题结构切分。
    """
    text = _TABLE_RE.sub(_table_to_markdown, text)

    def _bold_to_heading(match: re.Match) -> str:
        title = match.group(1).strip()
        # 太长的多半是正文里的整句加粗，不是标题
        if not title or len(title) > 40:
            return match.group(0)
        return f"{_heading_level(title)} {title}"

    return _BOLD_LINE_RE.sub(_bold_to_heading, text)


def detect_parks(text: str) -> str:
    """从文本里识别涉及哪些园区，返回用 | 连接的园区名，识别不到返回「通用」。"""
    hits = [
        park
        for park, keywords in PARK_KEYWORDS.items()
        if any(keyword in text for keyword in keywords)
    ]
    if not hits:
        return PARK_GENERIC
    # 「全球迪士尼票价对比」这类块会命中一大串园区，标成具体园区反而会被过滤掉
    if len(hits) >= PARK_GENERIC_THRESHOLD:
        return PARK_GENERIC
    return PARK_SEP.join(hits)


def _heading_path(metadata: dict) -> str:
    """把 h1/h2/h3 拼成「一、门票价格 > 1. 上海迪士尼度假区」这样的章节路径。"""
    parts = [metadata.get(key) for key in ("h1", "h2", "h3")]
    return " > ".join([part for part in parts if part])


def _with_context(name: str, heading: str, parks: str, content: str) -> str:
    """给块正文加上文档名、章节路径、园区前缀。

    切碎后的块常常只剩「成人票 449 元」，看不出是哪个园区哪一节。
    把上下文写进正文，向量化和重排时才有判据。
    """
    lines = [f"【文档】{name}"]
    if heading:
        lines.append(f"【章节】{heading}")
    lines.append(f"【园区】{parks}")
    lines.append("")
    lines.append(content)
    return "\n".join(lines)


def image_summary(doc: dict) -> str:
    """用图片名加一段 OCR 正文作为图片的检索摘要。"""
    text = normalize_markdown(doc.get("content") or "")
    lines = []
    for line in text.splitlines():
        line = line.strip().strip("#").strip()
        # 跳过空行和 markdown 表格的分隔线
        if line and set(line) - set("|-: "):
            lines.append(line)
    excerpt = " ".join(lines)[:IMAGE_SUMMARY_CHARS]
    return f"{doc['name']} {excerpt}".strip()


def merge_small_sections(sections: list, min_chars: int = MIN_SECTION_CHARS) -> list[tuple]:
    """把过短的相邻章节合并，返回 [(章节路径, 正文)]。章节路径取合并组里第一节的。"""
    merged: list[tuple] = []
    buffer_text = ""
    buffer_heading = ""

    for section in sections:
        if buffer_text:
            buffer_text += "\n\n" + section.page_content
        else:
            buffer_text = section.page_content
            buffer_heading = _heading_path(section.metadata)
        if len(buffer_text) >= min_chars:
            merged.append((buffer_heading, buffer_text))
            buffer_text = ""
            buffer_heading = ""

    # 末尾攒下的残余并入上一组，避免单独留一个碎块
    if buffer_text:
        if merged:
            heading, text = merged[-1]
            merged[-1] = (heading, text + "\n\n" + buffer_text)
        else:
            merged.append((buffer_heading, buffer_text))
    return merged


def split_document(doc: dict) -> list[Document]:
    """把一份文档按标题结构切块，超长块再递归切，并逐块标注园区。"""
    text = normalize_markdown(doc["content"])

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    sections = merge_small_sections(header_splitter.split_text(text))
    chunks: list[Document] = []
    for heading, body in sections:
        # 章节仍超长时二次切分，此时同章节的各小块共用一条标题路径
        pieces = text_splitter.split_text(body)
        for piece in pieces:
            body = piece.strip()
            if not body:
                continue
            # 文档名和章节名本身就是重要线索，一并参与园区识别
            parks = detect_parks(f"{doc['name']} {heading} {body}")
            chunks.append(
                Document(
                    page_content=_with_context(doc["name"], heading, parks, body),
                    metadata={
                        "name": doc["name"],
                        "source": doc["source"],
                        "md_path": doc["md_path"],
                        "heading": heading,
                        "parks": parks,
                        # 文本块不带 image_path，否则检索时会被当成图片过滤掉
                        "image_path": None,
                    },
                )
            )
    return chunks


def chunker(docs: list[dict]) -> list[Document]:
    """文本文档按标题结构切分；图片不切分，以带 image_path 的 Document 直接放入 chunks。"""
    chunks: list[Document] = []
    for doc in docs:
        if doc.get("content"):
            chunks.extend(split_document(doc))

    # 图片整张入库：正文用 OCR 摘要（给 docstore / 重排），原图路径留给多模态 embedding
    image_docs = []
    for doc in docs:
        if not doc.get("image_path"):
            continue
        summary = image_summary(doc)
        image_docs.append(
            Document(
                page_content=summary,
                metadata={
                    "name": doc["name"],
                    "source": doc["source"],
                    "md_path": doc["md_path"],
                    "heading": "",
                    "parks": detect_parks(f"{doc['name']} {doc.get('content') or ''}"),
                    "image_path": doc["image_path"],
                },
            )
        )
    chunks.extend(image_docs)
    return chunks


def load_chunks() -> list[Document]:
    """读已解析的 markdown 并切块。做成函数，避免 import 就跑一遍全量解析切分。"""
    return chunker(loader(parse=False))


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"共 {len(chunks)} 个 chunk")
    for i, chunk in enumerate(chunks):
        print(f"\n--- chunk {i} | {chunk.metadata.get('name')} ---")
        if chunk.metadata.get("image_path"):
            print(f"[图片] {chunk.metadata['image_path']}")
        else:
            print(chunk.page_content[:300])
        print(f"metadata: {chunk.metadata}")
