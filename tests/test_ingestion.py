import asyncio
import io
from unittest.mock import AsyncMock

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app import ingestion


def test_extract_unicode_without_broken_or_oversize_chunks():
    text = ("Aula 😊 são questões de revisão.\n\n" * 130).encode()
    rows = ingestion.extract("guia.md", text)
    assert len(rows) > 1
    assert [r["ordinal"] for r in rows] == list(range(len(rows)))
    assert all(0 < r["tokens"] <= 350 and "\ufffd" not in r["text"] for r in rows)


def test_pdf_preserves_page_numbers():
    writer = PdfWriter()
    for word in ("First", "Second"):
        page = writer.add_blank_page(300, 300)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 20 Td ({word}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    contents = io.BytesIO()
    writer.write(contents)
    rows = ingestion.extract("duas.pdf", contents.getvalue())
    assert [(r["page"], r["text"]) for r in rows] == [(1, "First"), (2, "Second")]


def run_upload(db, client):
    client.model = "gemini-embedding-2"
    return asyncio.run(ingestion.ingest(db, client, "curso", "guia", "Guia", "guia.txt", b"exemplo"))


def test_published_upload_avoids_embedding():
    db, client = AsyncMock(), AsyncMock()
    db.claim_document.return_value = {"version_id": "v", "status": "ready"}
    assert run_upload(db, client)["status"] == "ready"
    client.embed.assert_not_awaited()


def test_partial_retry_embeds_missing_ordinals_only(monkeypatch):
    db, client = AsyncMock(), AsyncMock()
    rows = [dict(ordinal=i, page=1, text=f"p{i}", tokens=2) for i in range(3)]
    monkeypatch.setattr(ingestion, "extract", lambda filename, data: rows)
    db.claim_document.return_value = dict(version_id="v", status="processing", lease="l", existing=[0, 1])
    client.embed.return_value = ([[0.1] * 1536], {"total_tokens": 2})
    assert run_upload(db, client)["embedding_tokens"] == 2
    client.embed.assert_awaited_once_with(["p2"], document_title="Guia")
    db.finish_document.assert_awaited_once_with("v", "l")


def test_bad_dimensions_never_publish():
    db, client = AsyncMock(), AsyncMock()
    db.claim_document.return_value = dict(version_id="v", status="processing", lease="l", existing=[])
    client.embed.return_value = ([[1.0]], {})
    with pytest.raises(RuntimeError):
        run_upload(db, client)
    db.finish_document.assert_not_awaited()
    db.fail_document.assert_awaited_once_with("v", "l")
