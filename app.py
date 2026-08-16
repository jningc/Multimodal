"""
园区多模态客服 UI：回答 + 出图 + 展示本次调用的 tool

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
]


def _index_ready() -> bool:
    """检查 FAISS 索引是否已建。"""
    return (INDEX_DIR / "index.faiss").exists()


def _render_result(result: dict) -> None:
    """展示 tool 名称、客服回答、附加图片。"""
    st.subheader("本次调用的 tool")
    if result["tools_called"]:
        st.code(" → ".join(result["tools_called"]))
    else:
        st.write("未调用 tool")

    st.subheader("回答")
    st.markdown(result["answer"])

    if result["images"]:
        st.subheader("附加图片")
        cols = st.columns(min(len(result["images"]), 2))
        for i, img in enumerate(result["images"]):
            path = Path(img["path"])
            with cols[i % len(cols)]:
                st.caption(img["name"])
                if path.exists():
                    st.image(str(path), use_container_width=True)
                else:
                    st.write(f"找不到文件：{path}")


def main():
    st.set_page_config(page_title="园区多模态客服", layout="wide")
    st.title("园区多模态客服")
    st.caption("图文检索 + 实时园区状态。Function Calling 选择 search / get_park_live。不是实时多模态。排队数据 Powered by ThemeParks.wiki。")

    if not _index_ready():
        st.error("向量索引不存在，请先在终端执行：`python embedding.py`")
        st.stop()

    if "input_question" not in st.session_state:
        st.session_state.input_question = ""

    with st.sidebar:
        st.header("示例问题")
        for i, q in enumerate(EXAMPLE_QUESTIONS):
            if st.button(q, use_container_width=True, key=f"example_{i}"):
                st.session_state.input_question = q
                st.session_state.trigger_ask = True

    question = st.text_input(
        "请输入问题",
        key="input_question",
        placeholder="例如：给我看看万圣节的海报",
    )

    if st.button("提问", type="primary"):
        if question.strip():
            st.session_state.trigger_ask = True
        else:
            st.warning("请输入问题后再提交。")

    if st.session_state.get("trigger_ask") and question.strip():
        st.session_state.trigger_ask = False
        with st.spinner("正在选择 tool 并生成回答…"):
            result = ask(question.strip())
        _render_result(result)


if __name__ == "__main__":
    main()
