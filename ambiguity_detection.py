from pydantic import BaseModel
from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage

class AmbiguityDecision(BaseModel):
    """Schema for abiguity dectection"""
    is_ambiguous: bool
    rewritten_query: Optional[str]
    reason: str


def detect_ambiguity(llm: ChatOpenAI, query: str) -> AmbiguityDecision:
    """Determine whether a user query is ambiguous using the provided LLM.

    Args:
        llm (ChatOpenAI): An LLM instance configured for structured output.
        query (str): The user query to analyze for ambiguity.

    Returns:
        AmbiguityDecision: Structured result indicating whether the query is
            ambiguous, an optional rewritten query, and a brief reason.
    """
    ambiguity_prompt = """
        You are an AI assistant that is responsible for query understanding.

        Determine whether the following user query is ambigous or not.

        A query is ambigous if:
        - It uses vague references (e.g., it, this, that, they).
        - It lacks a clear subjet, object or intent.
        - Multiple interpretations are possible without additional context.

        If the query is ambigous:
        - Set is_ambigous = true
        - Provide a rewritten_query that clarifies the user's intent as much as possible.
        - Provide a brief reason explaining why the query is considered ambigous.

        If the query is not ambigous:
        - Set is_ambigous = false
        - rewritten_query = null
        - Provide a brief reason explaining why the query is clear.

        User query:
        "{query}"
    """

    structured_llm = llm.with_structured_output(AmbiguityDecision)
    messages = [
        SystemMessage(content=ambiguity_prompt.format(query=query))
    ]

    return structured_llm.invoke(messages)