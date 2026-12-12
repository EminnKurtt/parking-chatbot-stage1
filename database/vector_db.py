import json

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from core.config import settings


def load_static_documents(path: str) -> list[Document]:
    """Load the static knowledge base; each document has an id and a visibility label."""
    with open(path, encoding="utf-8") as file:
        items = json.load(file)
    return [
        Document(page_content=item["text"], metadata={"id": item["id"], "visibility": item["visibility"]})
        for item in items
    ]


class VectorDatabase:
    """FAISS store with the static parking information.

    Documents labelled `internal` (staff codes, private contacts) are stored
    alongside public ones but are filtered out of every search, so they can
    never reach the LLM or the user.
    """

    def __init__(self, embeddings: Embeddings | None = None, docs_path: str | None = None):
        if embeddings is None:
            from langchain_openai import OpenAIEmbeddings

            embeddings = OpenAIEmbeddings()
        self.embeddings = embeddings
        self.documents = load_static_documents(docs_path or settings.STATIC_DOCS_PATH)
        self.vector_store = FAISS.from_documents(self.documents, self.embeddings)

    def get_static_retriever(self, k: int = 2):
        return self.vector_store.as_retriever(
            search_kwargs={"k": k, "fetch_k": 50, "filter": {"visibility": "public"}}
        )
