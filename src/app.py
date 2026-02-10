"""Streamlit UI for Company QA System."""
import json
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag import RAGEngine


def init_session():
    """Initialize session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "engine" not in st.session_state:
        st.session_state.engine = None
    if "api_key" not in st.session_state:
        st.session_state.api_key = None
    if "config_loaded" not in st.session_state:
        st.session_state.config_loaded = False


def load_config(config_path: str = "rag_store.json") -> dict:
    """Load Vector Store ID from config."""
    if not Path(config_path).exists():
        return None
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_api_key() -> str:
    """Get API key from env or sidebar input."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")

    # If not in environment, ask inline (minimal UI)
    if not api_key:
        api_key = st.text_input(
            "🔑 OpenAI API Key",
            type="password",
            help="Lấy từ https://platform.openai.com/api-keys",
        )

    return api_key


def init_engine(api_key: str, vector_store_id: str) -> RAGEngine:
    """Initialize RAG Engine."""
    try:
        engine = RAGEngine(
            api_key=api_key,
            vector_store_id=vector_store_id,
            config_path="rag_store.json",
        )
        return engine
    except Exception as e:
        st.error(f"❌ Lỗi khởi tạo engine: {e}")
        return None


def main():
    """Main Streamlit app."""
    st.set_page_config(page_title="Company QA - AIDIA", page_icon="📘", layout="wide")

    init_session()

    # Minimal top area: load config and API key (no sidebar controls)
    config = load_config()
    if not config:
        st.error(
            "❌ Chưa có config. Hãy chạy:\n\n" "```bash\npython src/ingest.py\n```"
        )
        return

    vs_id = config.get("vector_store_id")
    if not vs_id:
        st.error("❌ Vector Store ID không tìm thấy trong config.")
        return

    api_key = get_api_key()
    if not api_key:
        st.warning("⚠️  Vui lòng nhập API Key")
        return

    if not st.session_state.engine:
        st.session_state.engine = init_engine(api_key, vs_id)

    if not st.session_state.engine:
        return

    # ======================== MAIN ========================
    st.markdown("# ❤️‍🩹 Tool hỗ trợ cứu vớt các đồng lương ít ỏi")
    st.markdown("Cung cấp câu hỏi, tôi sẽ giúp trả lời ngắn gọn ⚠️ Lưu ý lên tin 90% thôi...!")
    st.info("Tool này chủ yếu phục vụ tra cứu nội bộ thông tin của AIDIA — chỉ dùng dữ liệu trong kho tài liệu công ty.")
    st.caption("quangnv")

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

    # ChatGPT-like input: st.chat_input supports Enter key natively
    st.markdown("---")
    
    DEFAULT_MAX_RESULTS = 6
    
    # st.chat_input automatically sends on Enter key press
    user_query = st.chat_input(
        "Nhập câu hỏi và bấm Enter...",
        key="chat_input",
    )
    
    if user_query:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_query})

        with st.chat_message("user"):
            st.markdown(user_query)

        # Get answer (enable search so we can detect exact matches/citations)
        with st.chat_message("assistant"):
            with st.spinner("⏳ Đang tìm kiếm..."):
                result = st.session_state.engine.answer(
                    query=user_query,
                    max_num_results=DEFAULT_MAX_RESULTS,
                    include_search_results=True,
                )

            answer = result.get("answer", "")
            confidence = result.get("confidence", "thấp")

            # Format MCQ answers: if starts with A., B., C., D., format as "Đáp án: ..."
            if answer and not answer.startswith("Đáp án:"):
                # Check if answer is MCQ style (starts with A., B., C., or D.)
                answer_stripped = answer.strip()
                if answer_stripped and answer_stripped[0] in "ABCD" and len(answer_stripped) > 1 and answer_stripped[1] == ".":
                    answer = f"Đáp án: {answer_stripped}"

            # Display answer with nicer formatting
            if answer.startswith("Đáp án:"):
                # MCQ concise style - display in bold
                st.markdown(f"**{answer}**")
            else:
                st.markdown(answer)

            # Display confidence indicator
            conf_emoji = {"cao": "✅", "cũng cũng": "⚠️", "thấp": "❌"}
            st.markdown(
                f"<small>{conf_emoji.get(confidence, '?')} "
                f"Độ tin cậy: {confidence.upper()}</small>",
                unsafe_allow_html=True,
            )

            # Display citations (if any)
            if result.get("citations"):
                with st.expander("📚 Nguồn tham chiếu"):
                    st.markdown("**Files:**")
                    for cite in result.get("citations", []):
                        st.markdown(f"- {cite}")

        # Add assistant message to history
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

        # Rerun to refresh UI and ensure input is reset/visible
        try:
            st.experimental_rerun()
        except Exception:
            pass


if __name__ == "__main__":
    main()
