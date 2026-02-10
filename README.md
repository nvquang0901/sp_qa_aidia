# 📘 Company QA System - RAG powered by OpenAI

Hệ thống tra cứu nội bộ công ty sử dụng **Retrieval-Augmented Generation (RAG)** với OpenAI Vector Store.

## 🎯 Tính năng

- ✅ **Dựa trên tài liệu thực tế**: Chỉ trả lời dựa vào dữ liệu trong folder `./data/`
- ✅ **Chống hallucination**: Nếu thiếu bằng chứng, sẽ nói rõ "Chưa thấy trong tài liệu"
- ✅ **Hiển thị nguồn**: Kèm danh sách file tham chiếu cho mỗi câu trả lời
- ✅ **Giao diện thân thiện**: Streamlit web UI, không cần DevOps
- ✅ **Hỗ trợ nhiều format**: PDF, TXT
- ✅ **Cấu hình linh hoạt**: Tuning số lượng kết quả tìm kiếm, toggles

## 📋 Prerequisites

- Python 3.10+
- OpenAI API Key (từ https://platform.openai.com/api-keys)

## 🚀 Cài đặt nhanh

### 1. Clone / Setup dự án

```bash
cd E:\QuangNV\Tool\search_qa_aidia\ver_2
```

### 2. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 3. Cấu hình API Key

Cách A: Tạo file `.env` (khuyên dùng)
```bash
# Copy template
cp .env.example .env

# Mở .env và thay YOUR_API_KEY
# OPENAI_API_KEY=sk-proj-xxxxx...
```

Cách B: Nhập khi chạy app (nếu không có `.env`)
- Khi chạy `streamlit run src/app.py`, sẽ có input field để nhập key

### 4. Ingest tài liệu (chạy 1 lần)

```bash
python src/ingest.py
```

**Điều này sẽ:**
- Quét folder `./data/` tìm tất cả `.pdf` và `.txt`
- Upload lên OpenAI Files API
- Tạo Vector Store (lập chỉ mục, vectorize)
- Lưu `vector_store_id` vào `./rag_store.json`
- Chờ đến khi Vector Store sẵn sàng (in ra progress)

**Output ví dụ:**
```
============================================================
🚀 Ingest Documents to OpenAI Vector Store
============================================================

📂 Tìm thấy 5 file:
  - noi_quy_aidia.pdf
  - qa_aidia_thang_1.pdf
  - qa_aidia_thang_1.txt
  - qa_dao_tao_aidia.txt
  - noi_dung_dao_tao_aibuddy.txt

⬆️  Uploading: noi_quy_aidia.pdf... ✅ (ID: 6xxxx...)
⬆️  Uploading: qa_aidia_thang_1.pdf... ✅ (ID: 6xxxx...)
...

🔨 Tạo Vector Store mới...
✅ Vector Store tạo thành công: vs_xxxxx

⏳ Chờ Vector Store ready (max 300s)...
  Status: completed | Files: 5/5

✅ Vector Store sẵn sàng!
✅ Lưu config vào rag_store.json

============================================================
✅ Ingest hoàn tất!
============================================================
Vector Store ID: vs_xxxxx
Số file: 5

Bước tiếp theo: streamlit run src/app.py
```

### 5. Chạy ứng dụng

```bash
streamlit run src/app.py
```

Trình duyệt sẽ mở tại: http://localhost:8501

## 💬 Sử dụng

1. **Nhập API Key** (nếu cần, trong sidebar)
2. **Gõ câu hỏi** vào input field, ví dụ:
   - "Giờ làm việc tiêu chuẩn là bao nhiêu?"
   - "Quy định về kỷ luật nếu vi phạm nội quy?"
   - "AI Buddy khác ChatGPT ở điểm nào?"
3. **Đọc câu trả lời** + **Nguồn tham chiếu** (mở mục "Nguồn tham chiếu" để xem)
4. **Xóa chat** bằng nút "Xóa chat history" trong sidebar

## 🔧 Cập nhật tài liệu

Khi bạn thêm file mới vào `./data/`:

```bash
# Xóa Vector Store cũ và tạo mới
python src/ingest.py --recreate
```

Hoặc nếu muốn giữ VS cũ và thêm file:
```bash
# (Hiện tại chưa hỗ trợ, phải --recreate)
# Trong tương lai có thể thêm tính năng incremental
```

## 📁 Cấu trúc dự án

```
ver_2/
├── src/
│   ├── app.py           # Streamlit UI
│   ├── ingest.py        # Upload & tạo Vector Store
│   ├── rag.py           # RAG Engine logic
│   └── __init__.py
├── data/                # Thư mục dữ liệu
│   ├── noi_quy_aidia.pdf
│   ├── qa_aidia_thang_1.pdf
│   ├── qa_aidia_thang_1.txt
│   ├── qa_dao_tao_aidia.txt
│   └── noi_dung_dao_tao_aibuddy.txt
├── .env                 # API Key (tự tạo từ .env.example)
├── .env.example         # Template
├── rag_store.json       # Auto-generate: vector_store_id + file mapping
├── requirements.txt     # Dependencies
└── README.md           # This file
```

## 🎓 Cách hoạt động RAG

```
                         OpenAI Ecosystem
                         ================

Step 1: INGEST (chạy 1 lần)
┌─────────────────────────────────────────────────────┐
│  ./data/*.pdf + *.txt                               │
│         ↓ upload                                     │
│  OpenAI Files API (file_id)                         │
│         ↓                                            │
│  OpenAI Vector Store (vectorize + index)            │
│         ↓ save                                       │
│  rag_store.json (vector_store_id)                   │
└─────────────────────────────────────────────────────┘

Step 2: ANSWER (mỗi lần user hỏi)
┌─────────────────────────────────────────────────────┐
│  User: "Giờ làm việc bao lâu?"                      │
│         ↓                                            │
│  OpenAI Messages API + file_search tool             │
│         ├─ Vector: query → embedding                │
│         ├─ Search: tìm chunks liên quan (top-5)    │
│         └─ Retrieve: lấy text + metadata            │
│         ↓                                            │
│  LLM (gpt-4o-mini):                                 │
│  System: "Chỉ dùng thông tin cung cấp"             │
│  Context: [top chunks]                              │
│  User prompt: "Giờ làm việc bao lâu?"               │
│         ↓                                            │
│  Assistant: "Theo nội quy... [file: noi_quy.pdf]" │
│         ↓ return                                     │
│  Citations + Answer + Confidence                    │
└─────────────────────────────────────────────────────┘
```

## ⚙️ Cấu hình Advanced

### Tuning retrieval quality

Trong `app.py` sidebar:
- **Max results**: Tăng từ 5 → 10 để lấy nhiều context hơn (nhưng có thể ra nhiều noise)
- **Hiển thị search results**: Bật để debug xem những chunks nào được trích

### Tuning LLM behavior

Chỉnh `system_instruction` trong `src/rag.py` method `_answer_with_messages_api()`:
```python
system_instruction = (
    "Bạn là trợ lý nội bộ công ty. "
    "... (custom message) ..."
)
```

### Model selection

Mặc định dùng `gpt-4o-mini` (rẻ + nhanh). Để đổi:
- Chỉnh `OPENAI_MODEL` trong `.env`
- Hoặc pass `model` param vào `RAGEngine.__init__()`

## 🐛 Troubleshooting

### Error: "Chưa có config"
→ Chạy `python src/ingest.py` trước

### Error: "API Key không hợp lệ"
→ Kiểm tra `.env` hoặc nhập lại trong sidebar

### Error: "Vector Store ID không tìm thấy"
→ File `rag_store.json` bị mất/hỏng, chạy lại `python src/ingest.py --recreate`

### Câu trả lời không đúng / báo "không tìm thấy"
→ Vector Store chưa xong hoặc dữ liệu không liên quan
→ Thử tăng `max_results` trong sidebar
→ Kiểm tra file có trong `./data/` không?

### "Không tìm thấy trong tài liệu" cho câu hỏi bình thường
→ Có thể câu hỏi phát biểu không rõ ràng
→ Thử hỏi lại cụ thể hơn, hoặc bật "Hiển thị search results" để xem chunks nào được lấy

## 📚 Tham khảo

- [OpenAI Files API](https://platform.openai.com/docs/api-reference/files)
- [OpenAI Vector Stores](https://platform.openai.com/docs/api-reference/vector-stores)
- [Streamlit Docs](https://docs.streamlit.io/)
- [RAG Best Practices](https://github.com/openai/cookbook/blob/main/examples/Assistants_RAG_example.ipynb)

## 📝 License

MIT

---

**Phát triển bởi:** AI Engineer: QuangNV, nvquang0901@gmail.com
**Ngày tạo:** 2026-02-10
