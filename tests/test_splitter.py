from ingestion.splitter import spilt_documents
from tests.helpers import doc


def test_short_page_stays_one_chunk_with_metadata():
    chunks = spilt_documents([doc("A short page.", page=3)])
    assert len(chunks) == 1
    assert chunks[0].page_content == "A short page."
    assert chunks[0].metadata["page"] == 3


def test_long_page_is_split_within_size_and_overlaps():
    words = " ".join(f"word{i}" for i in range(600))  # ~4,000 characters
    chunks = spilt_documents([doc(words)], chunk_size=1000, chunk_overlap=200)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 1000 for chunk in chunks)
    # Overlap: the end of one chunk appears again at the start of the next.
    last_word = chunks[0].page_content.split()[-1]
    assert last_word in chunks[1].page_content
