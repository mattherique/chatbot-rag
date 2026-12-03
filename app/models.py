import os

GENERATION_MODEL = "gemini-3.5-flash-lite"


def embedding_model():
    name = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    if name not in {"gemini-embedding-2", "gemini-embedding-001"}:
        raise ValueError("GEMINI_EMBEDDING_MODEL deve ser gemini-embedding-2 ou gemini-embedding-001")
    return name
