"""
园区多模态客服网页：FastAPI 提供 /ask，浏览器打开静态页对话。

用法:
  python app.py
"""
from pathlib import Path
from urllib.parse import quote, unquote

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from embedding import INDEX_DIR
from agent_ask import ask

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
OUTPUT_DIR = (ROOT / "output").resolve()

# 侧边栏一键演示。顺序就是十分钟走一遍的顺序：
# 纯文检索 → 跨园区追问 → 万圣节海报出图 → 实时排队 → 双 tool
EXAMPLE_QUESTIONS = [
    "上海迪士尼门票怎么买",
    "那香港呢",
    "给我看看万圣节的海报",
    "创极速光轮现在排多久",
    "今天乐园开门吗，顺便介绍一下门票",
]


class AskRequest(BaseModel):
    """浏览器发来的一轮提问。history / park 由前端自己记住并回传。"""
    question: str
    history: list[dict] = Field(default_factory=list)
    park: str | None = None


def _index_ready() -> bool:
    """检查 FAISS 索引是否已建。"""
    return (INDEX_DIR / "index.faiss").exists()


def _safe_image_path(raw: str) -> Path:
    """只允许读取 output/ 下的图片，避免任意文件被网页拉走。"""
    raw_path = Path(unquote(raw))
    if not raw_path.is_absolute():
        raw_path = ROOT / raw_path
    path = raw_path.resolve()
    path.relative_to(OUTPUT_DIR)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return path


def _image_payload(hit: dict) -> dict:
    """把本地路径转成网页可请求的地址。"""
    path = hit.get("path") or ""
    return {
        "name": hit.get("name") or "",
        "url": f"/api/image?path={quote(path, safe='')}",
    }


app = FastAPI(title="园区多模态客服")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    """打开聊天页。"""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status():
    """给页面判断索引在不在、示例问题有哪些。"""
    return {
        "index_ready": _index_ready(),
        "examples": EXAMPLE_QUESTIONS,
    }


@app.get("/api/image")
def image(path: str = Query(..., min_length=1)):
    """按检索命中的本地路径出图。"""
    try:
        file_path = _safe_image_path(path)
    except ValueError:
        raise HTTPException(status_code=403, detail="不允许访问该路径") from None
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="找不到图片") from None
    return FileResponse(file_path)


@app.post("/ask")
def ask_api(body: AskRequest):
    """提问入口：直接调用 agent_ask.ask。"""
    question = (body.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")
    if not _index_ready():
        raise HTTPException(status_code=503, detail="向量索引不存在，请先在终端执行：python embedding.py")

    # 只把 user/assistant 的正文传给模型，和原先网页的 history 格式一致
    history = [
        {"role": msg.get("role"), "content": msg.get("content") or ""}
        for msg in body.history
        if msg.get("role") in ("user", "assistant") and (msg.get("content") or "").strip()
    ]
    result = ask(question, history=history, park=body.park)
    return {
        "answer": result["answer"],
        "tools_called": result["tools_called"],
        "images": [_image_payload(img) for img in result["images"]],
        "sources": result.get("sources") or [],
        "park": result["park"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
