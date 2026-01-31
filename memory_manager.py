import os
import json
from datetime import datetime
from typing import List, Dict, Optional

import tiktoken
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from summary_schema import *

# =========================
# CONFIG
# =========================

MODEL_NAME = "gpt-4o-mini"
MAX_TOKEN = 100
RETAIN_LAST_N_MESSAGES = 3
SUMMARY_LOG_PATH = "logs"

# =========================
# MEMORY MANAGER
# =========================

class MemoryManager:
    def __init__(self, session_id: str, filename: str):
        """Initialize a MemoryManager for a session.

        Args:
            session_id (str): Unique identifier for the session.
            filename (str): Filename used for logging session summaries.
        """
        self.session_id = session_id
        self.filename = filename
        self.llm = ChatOpenAI(
            model=MODEL_NAME,
            temperature=0,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )

        # ⚠️ Structured output chỉ dùng schema LLM
        self.structured_llm = self.llm.with_structured_output(SessionMemoryLLM)

        self.chat_history: List[Dict[str, str]] = []
        self.long_term_memory: Optional[SessionMemory] = None

        self.encoder = tiktoken.encoding_for_model(MODEL_NAME)

    # =========================
    # TOKEN UTILS
    # =========================

    def count_tokens(self, text: str) -> int:
        """Return the token count for the given text using the configured encoder.

        Args:
            text (str): The text to tokenize and count.

        Returns:
            int: Number of tokens in the encoded text.
        """
        return len(self.encoder.encode(text))

    def get_context_text(self) -> str:
        """Build and return a single string representing the current chat history.

        Returns:
            str: Concatenated chat history lines in the form "role: content".
        """
        return "\n".join(
            f"{msg['role']}: {msg['content']}"
            for msg in self.chat_history
        )
    
    def log_session_summary(self):
        """Persist the current `long_term_memory` summary to the logs directory.

        Creates per-session folders and appends a JSON line representing the
        `long_term_memory` model dump to `session_summaries.jsonl`.
        """
        if not os.path.exists(SUMMARY_LOG_PATH):
            os.makedirs(SUMMARY_LOG_PATH)
        file_folder = os.path.join(SUMMARY_LOG_PATH, self.filename)
        if not os.path.exists(file_folder):
            os.makedirs(file_folder)
        filepath = os.path.join(file_folder, "session_summaries.jsonl")

        with open(filepath, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    self.long_term_memory.model_dump(),
                    default=str,
                    ensure_ascii=False
                ) + "\n"
            )


    # =========================
    # MAIN ENTRY
    # =========================

    def add_message(self, role: str, content: str):
        """Add a message to chat history and trigger summarization if needed.

        Args:
            role (str): The role of the message author (e.g., 'user' or 'assistant').
            content (str): The message content.
        """
        self.chat_history.append({"role": role, "content": content})

        context_text = self.get_context_text()
        token_count = self.count_tokens(context_text)

        print(f"[INFO] Current context tokens: {token_count}")

        if token_count > MAX_TOKEN:
            print("[INFO] Token limit exceeded → summarizing session")
            self.summarize_session()
        else:
            print("[INFO] Token limit not exceeded")

    # =========================
    # SUMMARIZATION
    # =========================

    def summarize_session(self):
        """Summarize the current chat history into structured session memory.

        The method sends the recent chat history to the structured LLM to
        extract `SessionMemoryLLM` information, converts it to a `SessionMemory`
        instance, writes the summary to disk, and trims the in-memory chat
        history to retain only the last N messages.
        """
        history_text = self.get_context_text()

        system_prompt = """
        You are an AI assistant that summarizes chat sessions.
        Extract structured session memory from the conversation.
        """

        human_prompt = f"""
        Chat History:
        {history_text}

        Previous Session Memory:
        {self.long_term_memory.session_summary if self.long_term_memory else "None"}
        """

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]

        llm_summary: SessionMemoryLLM = self.structured_llm.invoke(messages)

        start_idx = 0
        end_idx = len(self.chat_history) - 1

        self.long_term_memory = SessionMemory(
            session_id=self.session_id,
            timestamp=datetime.utcnow(),

            user_profile=llm_summary.user_profile,
            identified_entities=llm_summary.identified_entities,
            topics_discussed=llm_summary.topics_discussed,
            actions=llm_summary.actions,

            session_summary=llm_summary.message_summarized,
            message_range_summarized={
                "from": start_idx,
                "to": end_idx
            }
        )

        # Retain recent messages only
        self.chat_history = self.chat_history[-RETAIN_LAST_N_MESSAGES:]
        self.log_session_summary()

        print("[INFO] Summarization completed")
        print(json.dumps(self.long_term_memory.model_dump(), indent=2, default=str))

        new_token_count = self.count_tokens(self.get_context_text())
        print(f"[INFO] Tokens after summarization: {new_token_count}")
