"""RAG Engine using OpenAI Vector Store."""
import json
import os
from pathlib import Path
from typing import Optional
import difflib

from openai import OpenAI, APIError


class RAGEngine:
    """Manages RAG workflow with OpenAI Vector Store and File Search."""

    def __init__(
        self,
        api_key: str,
        vector_store_id: str,
        model: str = "gpt-4o-mini",
        config_path: str = "rag_store.json",
    ):
        """
        Initialize RAG Engine.

        Args:
            api_key: OpenAI API key
            vector_store_id: ID of the Vector Store
            model: OpenAI model to use
            config_path: Path to store config (default: rag_store.json)
        """
        self.client = OpenAI(api_key=api_key)
        self.vector_store_id = vector_store_id
        self.model = model
        self.config_path = config_path
        self._load_config()

    def _load_config(self) -> None:
        """Load file mapping from config."""
        self.file_mapping = {}
        if Path(self.config_path).exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
                self.file_mapping = config.get("file_mapping", {})

    def answer(
        self,
        query: str,
        max_num_results: int = 5,
        include_search_results: bool = False,
    ) -> dict:
        """
        Answer a question using RAG.

        Args:
            query: User's question
            max_num_results: Max number of search results
            include_search_results: Whether to include raw search results

        Returns:
            {
                "answer": "...",
                "citations": [...],
                "search_results": [...] (if include_search_results=True),
                "confidence": "cao|cũng cũng|thấp"
            }
        """
        try:
            # Use Responses API with file_search tool to find relevant documents
            base_tool = {"type": "file_search", "vector_store_ids": [self.vector_store_id]}
            tools = [dict(base_tool, **{"tool_input": {"max_num_results": max_num_results}})]

            include = ["file_search_call.results"] if include_search_results else None

            # Build simple input payload - ask LLM to search first
            search_prompt = (
                f"Tìm kiếm thông tin trong tài liệu để trả lời câu hỏi sau:\n\n{query}\n\n"
                "Sau đó, dựa trên tài liệu tìm được, hãy trả lời câu hỏi này một cách chính xác."
            )
            input_payload = [{"role": "user", "content": [{"type": "input_text", "text": search_prompt}]}]

            try:
                resp = self.client.responses.create(model=self.model, input=input_payload, tools=tools, include=include)
            except Exception:
                # Retry with minimal tool shape
                tools = [base_tool]
                resp = self.client.responses.create(model=self.model, input=input_payload, tools=tools, include=include)

            # Extract answer text from LLM response
            answer_text = getattr(resp, "output_text", None) or ""

            # Try alternative extraction
            if not answer_text:
                out = getattr(resp, "output", None)
                if out and isinstance(out, list):
                    parts = []
                    for item in out:
                        if isinstance(item, dict):
                            for c in item.get("content", []):
                                if c.get("type") == "output_text":
                                    parts.append(c.get("text", ""))
                    answer_text = "\n".join(parts).strip()

            # Extract search results if included
            search_results = []
            if include_search_results:
                # resp may include tool call results in resp.tool_calls or resp.included
                tool_calls = getattr(resp, "tool_calls", None)
                if tool_calls:
                    for tc in tool_calls:
                        if getattr(tc, "tool", None) == "file_search":
                            args = getattr(tc, "arguments", None)
                            if args and isinstance(args, dict):
                                results = args.get("results") or []
                                search_results.extend(results)
                else:
                    included = getattr(resp, "included", None) or (resp.get("included") if isinstance(resp, dict) else None)
                    if included and isinstance(included, list):
                        for item in included:
                            if isinstance(item, dict) and item.get("type") == "file_search_result":
                                search_results.append(item)

            # Extract citations from answer
            citations = self._extract_citations(answer_text)

            # Determine confidence: if LLM found answer in documents (not "Chưa thấy"), then cao
            if "Chưa thấy" in answer_text or "không tìm" in answer_text.lower():
                confidence = "thấp"
            else:
                # LLM found relevant information and answered
                confidence = "cao"

            return {"answer": answer_text, "citations": citations, "search_results": search_results, "confidence": confidence}

        except APIError as e:
            return {
                "answer": f"Lỗi khi gọi API: {str(e)}",
                "citations": [],
                "search_results": [],
                "confidence": "thấp",
            }

    def _answer_with_messages_api(
        self,
        query: str,
        max_num_results: int,
        include_search_results: bool,
    ) -> dict:
        """
        Use Messages API with file_search tool.
        """
        system_instruction = (
            "Bạn là trợ lý nội bộ công ty. "
            "LUÔN CHỈ dùng thông tin trong tài liệu được cung cấp. "
            "Nếu không có đủ bằng chứng, trả lời: 'Chưa thấy trong tài liệu hiện có.' "
            "Không được suy đoán hay bịa. "
            "Luôn trả lời bằng TIẾNG VIỆT. "
            "Trả lời ngắn gọn, đúng trọng tâm."
        )

        try:
            # Step 1: Create a new thread
            thread = self.client.beta.threads.create()

            # Step 2: Create a message in the thread
            self.client.beta.threads.messages.create(
                thread_id=thread.id,
                role="user",
                content=query,
            )

            # Step 3: Get or create assistant with file_search
            assistant = self.client.beta.assistants.create(
                name="Company QA Assistant",
                model=self.model,
                system_instructions=system_instruction,
                tools=[
                    {
                        "type": "file_search",
                    }
                ],
            )

            # Attach vector store to assistant
            assistant = self.client.beta.assistants.update(
                assistant_id=assistant.id,
                tool_resources={
                    "file_search": {"vector_store_ids": [self.vector_store_id]}
                },
            )

            # Step 4: Run the assistant
            run = self.client.beta.threads.runs.create(
                thread_id=thread.id,
                assistant_id=assistant.id,
            )

            # Poll until run completes
            import time

            while run.status not in ["completed", "failed", "requires_action"]:
                time.sleep(0.5)
                run = self.client.beta.threads.runs.retrieve(
                    thread_id=thread.id, run_id=run.id
                )

            if run.status == "failed":
                return {
                    "answer": "Lỗi khi xử lý câu hỏi.",
                    "citations": [],
                    "search_results": [],
                    "confidence": "thấp",
                }

            # Step 5: Get messages
            messages = self.client.beta.threads.messages.list(thread_id=thread.id)

            # Extract answer and citations
            answer_text = ""
            citations = []
            search_results = []

            for msg in messages.data:
                if msg.role == "assistant":
                    for content in msg.content:
                        if content.type == "text":
                            answer_text = content.text
                            # Parse citations from text (they come as file references)
                            citations = self._extract_citations(content.text)
                        elif content.type == "tool_use":
                            if include_search_results and hasattr(
                                content, "result"
                            ):
                                search_results.append(content.result)

            # Determine confidence based on citations
            confidence = "cao" if citations else "cũng cũng"
            if "Chưa thấy" in answer_text or "không tìm" in answer_text:
                confidence = "thấp"

            # Cleanup
            self.client.beta.assistants.delete(assistant.id)

            return {
                "answer": answer_text,
                "citations": citations,
                "search_results": search_results,
                "confidence": confidence,
            }

        except APIError as e:
            return {
                "answer": f"Lỗi API: {str(e)}",
                "citations": [],
                "search_results": [],
                "confidence": "thấp",
            }

    def _extract_citations(self, text: str) -> list:
        """
        Extract file citations from response text.
        OpenAI returns citations like: 【4:0†file_name.pdf】
        """
        import re

        citations = []
        # Pattern: 【 digit(s) : digit(s) † filename 】
        pattern = r"【[\d:]+†([^】]+)】"
        matches = re.findall(pattern, text)

        for filename in matches:
            filename = filename.strip()
            if filename not in citations:
                citations.append(filename)

        return citations
