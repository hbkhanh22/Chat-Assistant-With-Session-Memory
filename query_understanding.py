
from datetime import datetime
from typing import List, Dict, Optional
from pydantic import BaseModel
import json
from ambiguity_detection import detect_ambiguity
from clarify_question import clarify_question
from memory_manager import MemoryManager
from summary_schema import SessionMemory
import os


QUERY_LOGS_PATH = "logs"

class QueryUnderstanding(BaseModel):
    """Schema for query understanding"""
    original_query: str
    is_ambigous: bool
    rewritten_query: Optional[str]
    needed_context_from_memory: List[str]
    clarifying_questions: List[str]
    final_augmented_context: str

class QueryUnderstandingPipeline:
    def __init__(self, memory_manager: MemoryManager, original_query: str, filename: str):
        """Create a QueryUnderstandingPipeline for analyzing a single query.

        Args:
            memory_manager (MemoryManager): The memory manager instance to use for context and LLM access.
            original_query (str): The original user query to understand.
            filename (str): Filename used for logging results.
        """
        self.memory_manager = memory_manager
        self.structured_llm = self.memory_manager.llm.with_structured_output(QueryUnderstanding)
        self.query = original_query
        self.filename = filename

    def build_augmented_context(self, chat_history: List[Dict[str, str]], session_memory: SessionMemory, last_n: int = 5) -> str:
        """Build an augmented context string from chat history and session memory.

        Args:
            chat_history (List[Dict[str, str]]): Recent chat messages as role/content dicts.
            session_memory (SessionMemory): Persisted session memory summary (or None).
            last_n (int): Number of recent messages to include from chat_history.

        Returns:
            str: A combined context string suitable for feeding into an LLM.
        """
        context_parts = []

        if chat_history:
            recent_msgs = chat_history[-last_n:]
            recent_text = "\n".join(
                f"{m['role']}: {m['content']}" for m in recent_msgs
            )
            context_parts.append("Recent conversation:\n" + recent_text)

        if session_memory:
            context_parts.append(
                "Session summary:\n" + session_memory
            )

        return "\n\n".join(context_parts)
    
    def log_query_understanding(self, result: QueryUnderstanding):
        """Append a `QueryUnderstanding` result to the per-session query log.

        Args:
            result (QueryUnderstanding): The structured result to persist as JSONL.
        """
        if not os.path.exists(QUERY_LOGS_PATH):
            os.makedirs(QUERY_LOGS_PATH)
        file_folder = os.path.join(QUERY_LOGS_PATH, self.filename)
        if not os.path.exists(file_folder):
            os.makedirs(file_folder)
        filepath = os.path.join(file_folder, "query_understanding.jsonl")
        
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(result.model_dump(), ensure_ascii=False) + "\n"
            )

    def understand_query(self) -> QueryUnderstanding:
        """Run the full query understanding flow and return a structured result.

        The flow includes ambiguity detection, context augmentation, clarification
        question generation (if needed), logging, and returning a
        `QueryUnderstanding` instance.

        Returns:
            QueryUnderstanding: The structured understanding result.
        """

        # Step 1: Detect ambiguity and rewrite query
        ambiguity = detect_ambiguity(self.memory_manager.llm, self.query)

        rewritten_query = ambiguity.rewritten_query if ambiguity.is_ambiguous else self.query

        # Step 2: Build augmented context
        augmented_context = self.build_augmented_context(
            chat_history=self.memory_manager.chat_history,
            session_memory=self.memory_manager.long_term_memory.session_summary if self.memory_manager.long_term_memory else None,
            last_n=3
        )

        # Step 3: Clarify question if needed
        clarify_result = clarify_question(
            llm=self.memory_manager.llm,
            original_query=self.query,
            rewritten_query=rewritten_query,
            context=augmented_context
        )

        # Final result
        result = QueryUnderstanding(
            original_query=self.query,
            is_ambigous=ambiguity.is_ambiguous,
            rewritten_query=rewritten_query,
            needed_context_from_memory=(
                ["session_summary"] if ambiguity.is_ambiguous else []
            ),
            clarifying_questions=(
                clarify_result.clarifying_questions
                if clarify_result.need_clarification
                else []
            ),
            final_augmented_context=augmented_context
        )

        self.log_query_understanding(result)
        return result
