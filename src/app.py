"""Streamlit UI for Company QA System."""
import json
import os
import sys
import threading
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# ---------- PATH FIX (works both local & Streamlit Cloud) ----------
# If this file is src/app.py then project root = parent of src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag import RAGEngine  # noqa: E402


# ---------- PERFORMANCE CONTROLS ----------
# Limit concurrent expensive requests (OpenAI + retrieval)
MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT_REQUESTS", "3"))
_sem = threading.Semaphore(MAX_CONCURRENT_REQUESTS)

DEFAULT_MAX_RESULTS = int(os.getenv("DEFAULT_MAX_RESULTS", "4"))


@st.cache_resource(show_spinner=False)
def get_engine(api_key: str, vs_id: str):
    # Cache engine globally in the app process
    return RAGEngine(api_key=api_key, vector_store_id=vs_id, config_path="rag_store.json")


@st.cache_data(ttl=300, show_spinner=False)
def cached_answer(vs_id: str, query: str, max_num_results: int):
    """
    Cache answers for 5 minutes.
    vs_id included so cache invalidates if you change vector store.
    """
    # NOTE: engine is a cached resource; safe to use here
    engine = get_engine(st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", "")), vs_id)
    return engine.answer(query=query, max_num_results=max_num_results, include_search_results=True)


def init_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "engine" not in st.session_state:
        st.session_state.engine = None


def load_config(config_path: str = "rag_store.json") -> dict | None:
    p = PROJECT_ROOT / config_path if not Path(config_path).is_absolute() else Path(config_path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


from streamlit.errors import StreamlitSecretNotFoundError

def get_api_key() -> str:
    """
    Priority:
    1) Streamlit Cloud Secrets (nếu có)
    2) Environment variable
    3) .env (local)
    4) User input
    """
    # 1) Streamlit secrets (có thể không tồn tại ở local)
    try:
        api_key = st.secrets.get("OPENAI_API_KEY", None)
        if api_key:
            return api_key
    except StreamlitSecretNotFoundError:
        pass

    # 2) env
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return api_key

    # 3) .env (local)
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return api_key

    # 4) input
    return st.text_input(
        "🔑 OpenAI API Key",
        type="password",
        help="Lấy từ https://platform.openai.com/api-keys",
    )

def main():
    st.set_page_config(page_title="Company QA - AIDIA", page_icon="📘", layout="wide")
    init_session()

    config = load_config("rag_store.json")
    if not config:
        st.error("❌ Chưa có config. Hãy chạy:\n\n```bash\npython src/ingest.py\n```")
        return

    vs_id = config.get("vector_store_id")
    if not vs_id:
        st.error("❌ Vector Store ID không tìm thấy trong config.")
        return

    api_key = get_api_key()
    if not api_key:
        st.warning("⚠️ Vui lòng nhập API Key")
        return

    # Engine cached across users in the same process
    st.session_state.engine = get_engine(api_key, vs_id)
    if not st.session_state.engine:
        return

    # ======================== MAIN UI ========================
    st.markdown("# ❤️‍🩹 Tool hỗ trợ cứu vớt các đồng lương ít ỏi")
    st.markdown("Cung cấp câu hỏi, tôi sẽ giúp trả lời ngắn gọn ⚠️ Lưu ý lên tin 90% thôi...!")
    st.info("Tool này chủ yếu phục vụ tra cứu nội bộ thông tin của AIDIA — chỉ dùng dữ liệu trong kho tài liệu công ty.")
    st.caption(f"quangnv")

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "metadata" in message:
                meta = message["metadata"]
                if meta.get("citations"):
                    with st.expander("📚 Nguồn tham chiếu"):
                        st.markdown("**Files:**")
                        for cite in meta["citations"]:
                            st.markdown(f"- {cite}")
                        if meta.get("search_results"):
                            st.markdown("\n**Đoạn trích:**")
                            for result in meta["search_results"][:3]:
                                st.markdown(f"> {result[:200]}...")

    st.markdown("---")

    user_query = st.chat_input("Nhập câu hỏi và bấm Enter...", key="chat_input")

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("⏳ Đang tìm kiếm..."):
                # Limit concurrency so app doesn't freeze under load
                with _sem:
                    # Use cache (fast if repeated queries)
                    try:
                        result = cached_answer(vs_id, user_query, DEFAULT_MAX_RESULTS)
                    except Exception:
                        # Fallback to direct call (still protected by semaphore)
                        result = st.session_state.engine.answer(
                            query=user_query,
                            max_num_results=DEFAULT_MAX_RESULTS,
                            include_search_results=True,
                        )

            answer = result.get("answer", "")
            confidence = result.get("confidence", "thấp")

            # MCQ formatting
            if answer and not answer.startswith("Đáp án:"):
                a = answer.strip()
                if a and a[0] in "ABCD" and len(a) > 1 and a[1] == ".":
                    answer = f"Đáp án: {a}"

            if answer.startswith("Đáp án:"):
                st.markdown(f"**{answer}**")
            else:
                st.markdown(answer)

            conf_emoji = {"cao": "✅", "cũng cũng": "⚠️", "thấp": "❌"}
            st.markdown(
                f"<small>{conf_emoji.get(confidence, '?')} Độ tin cậy: {confidence.upper()}</small>",
                unsafe_allow_html=True,
            )

            if result.get("citations"):
                with st.expander("📚 Nguồn tham chiếu"):
                    st.markdown("**Files:**")
                    for cite in result.get("citations", []):
                        st.markdown(f"- {cite}")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "metadata": {
                    "citations": result.get("citations", []),
                    "search_results": result.get("search_results", []),
                    "confidence": confidence,
                },
            }
        )

        st.rerun()


if __name__ == "__main__":
    main()
