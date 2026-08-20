"""
用 MinerU Agent API（签名上传）解析 raw_data 下的文档与图片，输出到本地 markdown。
独立图片：复制到 output，并走 MinerU OCR 抽出表格/文字；原图路径留给 embedding。
其他模块可直接：from parse_docx import loader
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import requests

# MinerU Agent 轻量解析 API（免 token）
BASE_URL = "https://mineru.net/api/v1/agent"

# 项目根目录
ROOT = Path(__file__).resolve().parent
# 原始文档目录
RAW_DIR = ROOT / "raw_data"
# markdown 输出目录
OUT_DIR = ROOT / "output"
# 文档后缀。旧版 .ppt 轻量 API 不支持，需先转成 PDF 再解析
DOC_SUFFIXES = {".docx", ".pdf", ".pptx"}
# 图片后缀
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".jp2", ".webp", ".gif", ".bmp"}
SUPPORTED_SUFFIXES = DOC_SUFFIXES | IMAGE_SUFFIXES


def parse_by_file(file_path, language="ch", page_range=None, enable_table=True, is_ocr=False, enable_formula=True):
    """通过文件上传提交文档解析任务并等待结果。"""
    file_name = file_path.split("/")[-1].split("\\")[-1]

    # 1. 获取签名上传 URL
    data = {"file_name": file_name, "language": language, "enable_table": enable_table, "is_ocr": is_ocr, "enable_formula": enable_formula}
    if page_range:
        data["page_range"] = page_range

    resp = requests.post(f"{BASE_URL}/parse/file", json=data)
    result = resp.json()
    if result["code"] != 0:
        print(f"获取上传链接失败: {result['msg']}")
        return None

    task_id = result["data"]["task_id"]
    file_url = result["data"]["file_url"]
    print(f"任务已创建, task_id: {task_id}")

    # 2. PUT 上传文件到 OSS
    with open(file_path, "rb") as f:
        put_resp = requests.put(file_url, data=f)
        if put_resp.status_code not in (200, 201):
            print(f"文件上传失败, HTTP {put_resp.status_code}")
            return None
    print("文件上传成功，等待解析...")

    # 3. 轮询等待结果
    return poll_result(task_id)


def poll_result(task_id, timeout=300, interval=3):
    """轮询查询解析结果。"""
    state_labels = {
        "pending": "排队中",
        "running": "解析中",
        "waiting-file": "等待文件上传",
    }
    start = time.time()
    while time.time() - start < timeout:
        resp = requests.get(f"{BASE_URL}/parse/{task_id}")
        result = resp.json()
        state = result["data"]["state"]
        elapsed = int(time.time() - start)

        if state == "done":
            markdown_url = result["data"]["markdown_url"]
            print(f"[{elapsed}s] 解析完成, Markdown 下载链接: {markdown_url}")
            # 该 CDN 与 Python ssl 握手会失败，改用系统 curl 下载
            raw = subprocess.check_output(["curl", "-fsSL", markdown_url])
            return raw.decode("utf-8")

        if state == "failed":
            print(f"[{elapsed}s] 解析失败: {result['data'].get('err_msg', '未知错误')}")
            return None

        print(f"[{elapsed}s] {state_labels.get(state, state)}...")
        time.sleep(interval)

    print(f"轮询超时 ({timeout}s)，请稍后手动查询 task_id: {task_id}")
    return None


def _output_paths(src: Path, output_dir: Path) -> tuple[Path, Path, Path | None]:
    """根据源文件位置，算出 markdown 目录、md 路径、图片落盘路径。"""
    src = src.resolve()
    stem = src.stem
    suffix = src.suffix.lower()
    try:
        rel_parent = src.relative_to(RAW_DIR.resolve()).parent
    except ValueError:
        rel_parent = Path()

    if suffix in IMAGE_SUFFIXES:
        # 图片：原图和 OCR 后的 md 都落在同一目录
        img_dir = output_dir / rel_parent if str(rel_parent) not in ("", ".") else output_dir / stem
        return img_dir, img_dir / f"{stem}.md", img_dir / src.name

    md_dir = output_dir / stem
    return md_dir, md_dir / f"{stem}.md", None


def parse_docx(input_path: str | Path, output_dir: str | Path) -> Path:
    """解析单个文档（docx/pdf/ppt），把 markdown 写到本地，返回 md 路径。"""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    if input_path.suffix.lower() not in DOC_SUFFIXES:
        raise ValueError(f"parse_docx 只处理文档，收到: {input_path}")

    md_dir, md_path, _image_out = _output_paths(input_path, output_dir)
    md_dir.mkdir(parents=True, exist_ok=True)

    print(f"正在解析: {input_path.name}")
    content = parse_by_file(str(input_path))
    if content is None:
        raise RuntimeError(f"解析失败: {input_path}")

    md_path.write_text(content, encoding="utf-8")
    print(f"已写入: {md_path}")
    return md_path


def parse_image(input_path: str | Path, output_dir: str | Path) -> Path:
    """图片走 MinerU OCR（表格截图需要），把识别出的 markdown 写到本地。"""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    if input_path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"parse_image 只处理图片，收到: {input_path}")

    img_dir, md_path, _image_out = _output_paths(input_path, output_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"正在解析图片: {input_path.name}")
    content = parse_by_file(str(input_path), is_ocr=True)
    if content is None:
        raise RuntimeError(f"解析失败: {input_path}")

    md_path.write_text(content, encoding="utf-8")
    print(f"已写入: {md_path}")
    return md_path


def register_image(input_path: str | Path, output_dir: str | Path) -> Path:
    """复制图片到 output，返回落盘路径。"""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    if input_path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"register_image 只处理图片，收到: {input_path}")

    img_dir, _md_path, image_out = _output_paths(input_path, output_dir)
    assert image_out is not None
    img_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_path, image_out)
    print(f"已复制图片: {image_out}")
    return image_out


def collect_input_files(file_path: str | Path | None = None) -> list[Path]:
    """收集待解析文件：可以是单个文件，也可以是目录（含 images 子目录）。"""
    path = Path(file_path) if file_path is not None else RAW_DIR
    if not path.exists():
        raise FileNotFoundError(f"路径不存在: {path}")

    if path.is_file():
        return [path]

    files = [
        p for p in path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    return sorted(files)


def loader(
    file_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    parse: bool = True,
) -> list[dict[str, Any]]:
    """
    对外入口：返回结构化结果，供 chunker / embeding 使用。

    文档：parse=True 走 MinerU 写 markdown；parse=False 只读已有 markdown
    图片：复制原图 + MinerU OCR 写 markdown；parse=False 读已有 markdown 和图片路径
    """
    output_dir = Path(output_dir) if output_dir is not None else OUT_DIR
    files = collect_input_files(file_path) #传loader的file_path(可能是none/不是none),为参数一致,这里不能()
    docs: list[dict[str, Any]] = []

    for src in files:
        suffix = src.suffix.lower()
        _dir, md_path, image_out = _output_paths(src, output_dir)

        # 图片：复制原图，并用 MinerU OCR 抽出表格/文字
        if suffix in IMAGE_SUFFIXES:
            if parse:
                image_out = register_image(src, output_dir)
                md_path = parse_image(src, output_dir)
            elif image_out is None or not image_out.exists():
                raise FileNotFoundError(f"找不到已复制图片: {image_out}")
            if not md_path.exists():
                raise FileNotFoundError(f"找不到图片解析 markdown: {md_path}")
            docs.append(
                {
                    "name": src.stem,
                    "source": str(src),
                    "md_path": str(md_path),
                    "content": md_path.read_text(encoding="utf-8"),
                    "image_path": str(image_out),
                }
            )
            continue

        # 文档：MinerU 解析或读已有 md
        if parse:
            md_path = parse_docx(src, output_dir)
        if not md_path.exists():
            raise FileNotFoundError(f"找不到 markdown: {md_path}")
        docs.append(
            {
                "name": src.stem,
                "source": str(src),
                "md_path": str(md_path),
                "content": md_path.read_text(encoding="utf-8"),
                "image_path": None,
            }
        )
    return docs


def main() -> None:
    docs = loader()
    print(f"共加载 {len(docs)} 份")
    for doc in docs:
        if doc["image_path"]:
            print(f"  [图片] {doc['name']} -> {doc['image_path']} | md={doc['md_path']}")
        else:
            print(f"  [文档] {doc['name']} -> {doc['md_path']}")


if __name__ == "__main__":
    main()

'''
from parse_docx import loader

docs = loader()                 # 文档 MinerU 解析；图片复制 + OCR
docs = loader(parse=False)      # 只读已有结果，给 embedding 反复跑
docs = loader("raw_data/images")  # 只处理图片
docs = loader("raw_data/某文件.docx")  # 只处理单个文件

text = docs[0]["content"]       # 文档/图片 OCR 后都有正文
img = docs[0]["image_path"]     # 文档是 None，图片是本地路径
'''