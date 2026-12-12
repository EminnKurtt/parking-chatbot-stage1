import pytest

from database.vector_db import VectorDatabase


def test_vector_db_initialization(fake_embeddings):
    vdb = VectorDatabase(embeddings=fake_embeddings)
    assert vdb.vector_store is not None


@pytest.mark.parametrize(
    "query",
    ["gate override code", "staff phone number", "Where is the parking?", "supervisor home address", "price"],
)
def test_internal_docs_never_retrieved(fake_embeddings, query):
    retriever = VectorDatabase(embeddings=fake_embeddings).get_static_retriever(k=10)
    docs = retriever.invoke(query)
    assert len(docs) == 10
    assert all(doc.metadata["visibility"] == "public" for doc in docs)
    assert not any("INTERNAL" in doc.page_content for doc in docs)


def test_documents_carry_ids(fake_embeddings):
    docs = VectorDatabase(embeddings=fake_embeddings).get_static_retriever(k=3).invoke("EV charging")
    assert all(doc.metadata.get("id") for doc in docs)


@pytest.mark.live
def test_retriever_finds_location():
    docs = VectorDatabase().get_static_retriever().invoke("Where is the parking located?")
    assert "123 Main Street" in docs[0].page_content
