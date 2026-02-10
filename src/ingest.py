"""Ingest documents into OpenAI Vector Store."""
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
import openai
from openai import OpenAI, APIError


def get_api_key() -> str:
    """Get API key from environment or user input."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        print("⚠️  OPENAI_API_KEY not found in .env")
        api_key = input("Nhập OpenAI API Key: ").strip()

    if not api_key:
        raise ValueError("API key không được để trống!")

    return api_key


def get_data_folder() -> Path:
    """Get data folder path."""
    data_dir = Path(__file__).parent.parent / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Folder ./data không tồn tại: {data_dir}")
    return data_dir


def load_config(config_path: str = "rag_store.json") -> dict:
    """Load existing config if available."""
    if Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_config(config: dict, config_path: str = "rag_store.json") -> None:
    """Save config to file."""
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"✅ Lưu config vào {config_path}")


def upload_files(
    client: OpenAI,
    data_dir: Path,
    supported_exts: tuple = (".pdf", ".txt"),
) -> list:
    """Upload all supported files to OpenAI."""
    files = list(data_dir.glob("*"))
    files = [f for f in files if f.is_file() and f.suffix.lower() in supported_exts]

    if not files:
        raise FileNotFoundError(
            f"Không tìm file nào trong {data_dir} (hỗ trợ: {supported_exts})"
        )

    print(f"\n📂 Tìm thấy {len(files)} file:")
    for f in files:
        print(f"  - {f.name}")

    uploaded_files = []
    for file_path in files:
        try:
            print(f"\n⬆️  Uploading: {file_path.name}...", end=" ", flush=True)
            # Ensure API key is available for fallback openai usage
            if os.getenv("OPENAI_API_KEY") is None:
                # Set for underlying openai module usage
                os.environ["OPENAI_API_KEY"] = client.api_key if hasattr(client, "api_key") else os.getenv("OPENAI_API_KEY", "")

            with open(file_path, "rb") as f:
                # Try modern SDK call first
                response = None
                # Try upload using allowed purposes in modern OpenAI SDK
                excs = []
                if hasattr(client, "files") and hasattr(client.files, "create"):
                    # Allowed purposes per API: fine-tune, assistants, batch, user_data, vision, evals
                    for purpose in ("user_data", "assistants", "fine-tune", "batch", "vision", "evals"):
                        try:
                            f.seek(0)
                            response = client.files.create(file=f, purpose=purpose)
                            break
                        except Exception as e:
                            excs.append((f"files.create(purpose={purpose})", repr(e)))
                            continue

                # As a fallback, try tuple form if simple form failed
                if response is None and hasattr(client, "files") and hasattr(client.files, "create"):
                    try:
                        f.seek(0)
                        response = client.files.create(file=(file_path.name, f), purpose="user_data")
                    except Exception as e:
                        excs.append(("files.create(tuple, purpose=user_data)", repr(e)))

                if response is None and hasattr(client, "files") and hasattr(client.files, "upload"):
                    try:
                        f.seek(0)
                        response = client.files.upload(file=(file_path.name, f))
                    except Exception as e:
                        excs.append(("files.upload", repr(e)))

                if response is None:
                    print("\n⚠️  Upload methods tried (errors):")
                    for m, ex in excs:
                        print(f"  - {m}: {ex}")
                    raise RuntimeError(
                        "Không upload được file với client.files API. Kiểm tra phiên bản openai-python SDK và API key."
                    )
            file_id = getattr(response, "id", None) or (response.get("id") if isinstance(response, dict) else None)
            uploaded_files.append({"file_id": file_id, "filename": file_path.name})
            display_id = file_id[:12] + "..." if file_id else "(no-id)"
            print(f"✅ (ID: {display_id})")
        except APIError as e:
            print(f"❌ Lỗi: {e}")
            sys.exit(1)

    return uploaded_files


def create_vector_store(
    client: OpenAI,
    uploaded_files: list,
    recreate: bool = False,
) -> str:
    """Create or reuse Vector Store."""
    config = load_config()
    existing_vs_id = config.get("vector_store_id")

    if existing_vs_id and not recreate:
        print(f"\n📦 Sử dụng Vector Store hiện có: {existing_vs_id}")
        return existing_vs_id

    if recreate and existing_vs_id:
        print(f"\n🗑️  Xóa Vector Store cũ: {existing_vs_id}")
        try:
            if hasattr(client, "vector_stores") and hasattr(client.vector_stores, "delete"):
                client.vector_stores.delete(existing_vs_id)
            else:
                client.beta.vector_stores.delete(existing_vs_id)
        except Exception as e:
            print(f"⚠️  Không xóa được: {e}")

    # Create new vector store
    print("\n🔨 Tạo Vector Store mới...")
    file_ids = [f["file_id"] for f in uploaded_files]

    # Create using available SDK surface
    if hasattr(client, "vector_stores") and hasattr(client.vector_stores, "create"):
        vs = client.vector_stores.create(name="Company Knowledge Base", file_ids=file_ids)
    else:
        vs = client.beta.vector_stores.create(name="Company Knowledge Base", file_ids=file_ids)

    vs_id = getattr(vs, "id", None) or (vs.get("id") if isinstance(vs, dict) else None)
    print(f"✅ Vector Store tạo thành công: {vs_id}")
    return vs_id


def poll_vector_store_status(
    client: OpenAI,
    vector_store_id: str,
    max_wait: int = 300,
) -> bool:
    """Poll until vector store is ready."""
    print(f"\n⏳ Chờ Vector Store ready (max {max_wait}s)...")
    start_time = time.time()

    while time.time() - start_time < max_wait:
        if hasattr(client, "vector_stores") and hasattr(client.vector_stores, "retrieve"):
            vs = client.vector_stores.retrieve(vector_store_id)
        else:
            vs = client.beta.vector_stores.retrieve(vector_store_id)

        file_counts = getattr(vs, "file_counts", None) or (vs.get("file_counts") if isinstance(vs, dict) else None)
        status = getattr(vs, "status", None) or (vs.get("status") if isinstance(vs, dict) else None)
        completed = getattr(file_counts, "completed", None) or (file_counts.get("completed") if isinstance(file_counts, dict) else "?")
        total = getattr(file_counts, "total", None) or (file_counts.get("total") if isinstance(file_counts, dict) else "?")

        print(f"  Status: {status} | Files: {completed}/{total}", end="\r")

        if status == "completed":
            print("\n✅ Vector Store sẵn sàng!")
            return True
        elif status == "failed":
            print("\n❌ Vector Store thất bại!")
            return False

        time.sleep(1)

    print("\n⏱️  Timeout!")
    return False


def main():
    """Main ingestion workflow."""
    import argparse

    parser = argparse.ArgumentParser(description="Ingest documents to Vector Store")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Xóa Vector Store cũ và tạo mới",
    )
    parser.add_argument(
        "--config",
        default="rag_store.json",
        help="Path to config file (default: rag_store.json)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("🚀 Ingest Documents to OpenAI Vector Store")
    print("=" * 60)

    try:
        # 1. Get API key
        api_key = get_api_key()
        client = OpenAI(api_key=api_key)

        # 2. Get data folder
        data_dir = get_data_folder()

        # 3. Upload files
        uploaded_files = upload_files(client, data_dir)

        # 4. Create/reuse vector store
        vs_id = create_vector_store(
            client, uploaded_files, recreate=args.recreate
        )

        # 5. Poll until ready
        is_ready = poll_vector_store_status(client, vs_id)

        if not is_ready:
            print("❌ Vector Store không sẵn sàng. Hãy thử lại sau.")
            sys.exit(1)

        # 6. Save config
        config = {
            "vector_store_id": vs_id,
            "file_mapping": {f["filename"]: f["file_id"] for f in uploaded_files},
            "total_files": len(uploaded_files),
        }
        save_config(config, args.config)

        print("\n" + "=" * 60)
        print("✅ Ingest hoàn tất!")
        print("=" * 60)
        print(f"Vector Store ID: {vs_id}")
        print(f"Số file: {len(uploaded_files)}")
        print(f"\nBước tiếp theo: streamlit run src/app.py")

    except (KeyboardInterrupt, ValueError, FileNotFoundError) as e:
        print(f"\n❌ Lỗi: {e}")
        sys.exit(1)
    except APIError as e:
        print(f"\n❌ Lỗi API: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
