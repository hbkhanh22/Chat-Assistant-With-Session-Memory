from pydantic import BaseModel
from typing import Optional, List
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage


class ClarifyQuestion(BaseModel):
    """Schema for clarifying questions"""
    need_clarification: bool
    clarifying_questions: List[str]
    reason: str


def clarify_question(llm: ChatOpenAI, original_query: str, rewritten_query: str, context: str) -> ClarifyQuestion:
    """Decide whether a clarified query still needs user clarification and generate questions.

    Args:
        llm (ChatOpenAI): An LLM instance configured for structured output.
        original_query (str): The original user query.
        rewritten_query (str): A rewritten/clarified version of the query, if available.
        context (str): Available conversation context to inform clarification.

    Returns:
        ClarifyQuestion: Structured result indicating whether clarification is needed,
            a list of clarifying questions (1-3) if needed, and the reason.
    """
    clarify_prompt = """
        You are an AI assistant that is responsible for resolving ambiguity in user queries.

        Given:
        - The original user query.
        - A rewritten (clarified) version of the query (if available)
        - The available conversation context

        Your task:
        1. Decide whether the query is still unclear and needs clarification from the user.
        2. If clarification is needed:
        - Generate between 1 and 3 clarifying questions.
        - Questions should be concise, non-redundant, and directly address the ambiguity.
        3. If no clarification is needed:
        - Set need_clarification = false
        - clarifying_questions = []

        Do NOT invent details. Ask only what is necessary to clarify the user's intent.

        Original query:
        "{original_query}"

        Rewritten query:
        "{rewritten_query}"

        Available context:
        "{context}"

    """

    structured_llm = llm.with_structured_output(ClarifyQuestion)
    messages = [
        SystemMessage(content=clarify_prompt.format(
            original_query=original_query,
            rewritten_query=rewritten_query if rewritten_query else "None",
            context=context or "No relevant context available"
        ))
    ]

    return structured_llm.invoke(messages)