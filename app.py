"""
园区多模态客服 UI：多轮聊天 + 出图 + 展示本次调用的 tool

用法:
  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from embedding import INDEX_DIR
from agent_ask import ask

EXAMPLE_QUESTIONS = [
    "上海迪士尼门票怎么买",
    "给我看看万圣节的海报",
    "创极速光轮现在排多久",
    "今天乐园开门吗，顺便介绍一下门票",
    "那香港呢",
]


def _index_ready() -> bool:
    """检查 FAISS 索引是否已建。"""
    return (INDEX_DIR / "index.faiss").exists()


def _render_images(images: list[dict]) -> None:
    """在聊天气泡里展示本轮命中的图片。"""
    if not images:
        return
    cols = st.columns(min(len(images), 2))
    for i, img in enumerate(images):
        path = Path(img["path"])
        with cols[i % len(cols)]:
            st.caption(img["name"])
            if path.exists():
                st.image(str(path), use_container_width=True)
            else:
                st.write(f"找不到文件：{path}")


def _render_message(msg: dict) -> None:
    """渲染一条聊天消息，助手消息附带 tool 轨迹、园区和图片。"""
    with st.chat_message(msg["role"]):
        meta = []
        if msg.get("tools"):
            meta.append("调用 tool：" + " → ".join(msg["tools"]))
        elif msg["role"] == "assistant":
            meta.append("未调用 tool")
        if msg.get("park"):
            meta.append(f"园区：{msg['park']}")
        if meta:
            st.caption(" | ".join(meta))
        st.markdown(msg["content"])
        _render_images(msg.get("images") or [])


def _history_for_model() -> list[dict]:
    """把界面上的聊天记录转成 ask() 需要的历史格式。"""
    return [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state.messages
    ]


def _init_state() -> None:
    """初始化会话状态。park 记住上一轮在问哪个园区，供追问延续话题。"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "park" not in st.session_state:
        st.session_state.park = None


def main():
    st.set_page_config(page_title="园区多模态客服", layout="wide")
    st.title("园区多模态客服")
    st.caption("图文检索 + 实时园区状态。Function Calling 选择 search / get_park_live。不是实时多模态。排队数据 Powered by ThemeParks.wiki。")

    if not _index_ready():
        st.error("向量索引不存在，请先在终端执行：`python embedding.py`")
        st.stop()

    _init_state()

    with st.sidebar:
        st.header("示例问题")
        st.caption("「那香港呢」用来试追问，先问一个上海的问题再点它。")
        for i, q in enumerate(EXAMPLE_QUESTIONS):
            if st.button(q, use_container_width=True, key=f"example_{i}"):
                st.session_state.pending = q
        st.divider()
        if st.button("清空对话", use_container_width=True):
            st.session_state.messages = []
            st.session_state.park = None
            st.session_state.pop("pending", None)
            st.rerun()

    for msg in st.session_state.messages:
        _render_message(msg)

    question = st.chat_input("请输入问题") or st.session_state.pop("pending", None)
    if not question or not question.strip():
        return

    question = question.strip()
    user_msg = {"role": "user", "content": question}
    # 取历史要赶在把本轮问题加进去之前，否则当前这句会重复出现在上下文里
    history = _history_for_model()
    st.session_state.messages.append(user_msg)
    _render_message(user_msg)

    with st.spinner("正在选择 tool 并生成回答…"):
        result = ask(question, history=history, park=st.session_state.park)

    st.session_state.park = result["park"]
    assistant_msg = {
        "role": "assistant",
        "content": result["answer"],
        "tools": result["tools_called"],
        "images": result["images"],
        "park": result["park"],
    }
    st.session_state.messages.append(assistant_msg)
    _render_message(assistant_msg)


if __name__ == "__main__":
    main()
