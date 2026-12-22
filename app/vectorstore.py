from langchain_cohere import CohereEmbeddings
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

from app.config import (
    COHERE_API_KEY,
    COHERE_EMBED_MODEL,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
    TOP_K,
)


_embeddings: CohereEmbeddings | None = None
_index = None

# vector store is set up lazily in build_index() so the app can start
# even before any documents are indexed
_vector_store: PineconeVectorStore | None = None


def _init_clients() -> None:
    """validates required env vars and lazily creates Cohere/Pinecone clients."""
    global _embeddings, _index

    missing = [
        name for name, val in (
            ("COHERE_API_KEY", COHERE_API_KEY),
            ("PINECONE_API_KEY", PINECONE_API_KEY),
            ("PINECONE_INDEX_NAME", PINECONE_INDEX_NAME),
        )
        if not val
    ]
    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s): {', '.join(missing)}"
        )

    if _embeddings is None:
        _embeddings = CohereEmbeddings(
            model=COHERE_EMBED_MODEL,
            cohere_api_key=COHERE_API_KEY,
        )

    if _index is None:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        _index = pc.Index(PINECONE_INDEX_NAME)


def build_index(chunks: list[Document]) -> None:
    """
    embeds chunks via cohere and upserts them into the pinecone namespace.
    wipes the namespace first so re-indexing on restart doesn't stack duplicates.
    """
    global _vector_store

    _init_clients()

    # clear existing vectors in this namespace to avoid duplicates
    try:
        _index.delete(delete_all=True, namespace=PINECONE_NAMESPACE)
        print(f"[vectorstore] cleared namespace '{PINECONE_NAMESPACE}'")
    except Exception as exc:
        # namespace may not exist yet on first run, but surface the warning
        print(f"[vectorstore] skipped clearing namespace '{PINECONE_NAMESPACE}': {exc}")

    _vector_store = PineconeVectorStore(
        embedding=_embeddings,
        index=_index,
        namespace=PINECONE_NAMESPACE,
    )

    ids = _vector_store.add_documents(documents=chunks)
    print(f"[vectorstore] upserted {len(ids)} vectors")


def retrieve(query: str, k: int = TOP_K) -> list[Document]:
    """
    embeds the query and returns the top-k most similar chunks.
    raises if the index has not been built yet.
    """
    if _vector_store is None:
        raise RuntimeError("vector store not initialised — call build_index() first")

    return _vector_store.similarity_search(query, k=k)