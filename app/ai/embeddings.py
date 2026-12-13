from enum import StrEnum
from functools import cache

from langchain.embeddings import init_embeddings
from langfuse import observe

from app.config import settings


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


@cache
def get_embeddings():
    return init_embeddings(
        settings.embedding_model,
        api_key=settings.chat_model_api_key,
        dimensions=settings.embedding_dimensions,
    )


@observe()
def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    embeddings = get_embeddings()

    if task_type == EmbeddingTaskType.RETRIEVAL_QUERY:
        return [embeddings.embed_query(text) for text in texts]

    return embeddings.embed_documents(texts)
