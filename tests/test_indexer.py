from langchain_core.embeddings import DeterministicFakeEmbedding

import ingestion.indexer as indexer
from ingestion.indexer import load_or_create_vector_store
from tests.helpers import doc


class CountingEmbeddings(DeterministicFakeEmbedding):
    """Fake embeddings (no OpenAI calls) that count how often documents are embedded."""
    calls: int = 0

    def embed_documents(self, texts):
        self.calls += 1
        return super().embed_documents(texts)


def test_index_is_saved_then_loaded_and_rebuilt_when_pdf_changes(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 version one")
    index_dir = str(tmp_path / "index")
    chunks = [doc("first chunk"), doc("second chunk", page=1)]
    embeddings = CountingEmbeddings(size=8)

    # 1st start: nothing saved yet, so it embeds and saves.
    store = load_or_create_vector_store(chunks, str(pdf), index_dir, embeddings)
    assert embeddings.calls == 1
    assert (tmp_path / "index" / indexer.FINGERPRINT_FILE).exists()

    # 2nd start, same PDF: loaded from disk, no new embedding.
    loaded = load_or_create_vector_store(chunks, str(pdf), index_dir, embeddings)
    assert embeddings.calls == 1
    assert loaded.index.ntotal == store.index.ntotal == 2

    # PDF changed: rebuilt.
    pdf.write_bytes(b"%PDF-1.4 version two")
    load_or_create_vector_store(chunks, str(pdf), index_dir, embeddings)
    assert embeddings.calls == 2


def test_changed_chunk_settings_force_a_rebuild(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 same file")
    index_dir = str(tmp_path / "index")
    embeddings = CountingEmbeddings(size=8)

    load_or_create_vector_store([doc("a chunk")], str(pdf), index_dir, embeddings)
    monkeypatch.setattr(indexer, "CHUNK_SIZE", 500)
    load_or_create_vector_store([doc("a chunk")], str(pdf), index_dir, embeddings)

    assert embeddings.calls == 2
