"""
Factory for Google Gemini chat models. Every node asks for its own LLM handle here
instead of importing ChatGoogleGenerativeAI directly, so tagging/temperature/streaming
stay consistent and easy to change in one place.
"""
from typing import List, Optional

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings


def get_llm(
    temperature: float = 0.0,
    streaming: bool = False,
    tags: Optional[List[str]] = None,
) -> ChatGoogleGenerativeAI:
    
    if not settings.google_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Please add it to your .env file. "
            "You can get a free key from https://aistudio.google.com/app/apikey"
        )
    
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=temperature,
        streaming=streaming,
    )
    
    if tags:
        llm = llm.with_config(tags=tags)
        
    return llm
