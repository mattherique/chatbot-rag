import asyncio
from bisect import bisect_left
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path

import tiktoken
from pypdf import PdfReader
from pypdf.errors import PyPdfError

CHUNK_SIZE = 350
OVERLAP = 50
BATCH_SIZE = 32
MAX_BYTES = 8 * 1024 * 1024
MAX_PAGES = 400
MAX_CHARS = 1_000_000
FINGERPRINT = (
    f"pages-v1:pypdf-{version('pypdf')}:paragraphs-v1:"
    f"cl100k_base-{version('tiktoken')}:{CHUNK_SIZE}:{OVERLAP}:1536"
)


def _pages(filename, data):
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md"}:
        try:
            yield 1, data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("O documento de texto deve usar UTF-8.") from exc
    elif suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted or len(reader.pages) > MAX_PAGES:
                raise ValueError("PDF protegido ou acima do limite de páginas.")
            for index, page in enumerate(reader.pages, 1):
                yield index, page.extract_text() or ""
        except (PyPdfError, RecursionError) as exc:
            raise ValueError("Não foi possível ler este PDF.") from exc
    else:
        raise ValueError("Formatos aceitos: PDF, Markdown e TXT.")


def _passages(text, encoder):
    # Offsets map tokens back to original Unicode; decoding arbitrary token slices
    # can corrupt a character that spans a boundary.
    tokens = encoder.encode_ordinary(text)
    if not tokens:
        return
    _, offsets = encoder.decode_with_offsets(tokens)
    offsets.append(len(text))
    start = 0
    while start < len(tokens):
        end = min(start + CHUNK_SIZE, len(tokens))
        if end < len(tokens):
            floor = offsets[start + CHUNK_SIZE // 2]
            boundary = text.rfind("\n\n", floor, offsets[end])
            if boundary > floor:
                end = bisect_left(offsets, boundary, start + 1, end)
        passage = text[offsets[start]:offsets[end]].strip()
        length = len(encoder.encode_ordinary(passage))
        while length > CHUNK_SIZE:
            end -= 1
            passage = text[offsets[start]:offsets[end]].strip()
            length = len(encoder.encode_ordinary(passage))
        if passage:
            yield passage, length
        if end == len(tokens):
            break
        start = max(start + 1, end - OVERLAP)


def extract(filename, data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Arquivo vazio ou acima de 8 MiB.")
    encoder = tiktoken.get_encoding("cl100k_base")
    rows = []
    size = 0
    for page, text in _pages(filename, data):
        size += len(text)
        if size > MAX_CHARS or "\x00" in text:
            raise ValueError("Texto inválido ou acima do limite de extração.")
        for passage, tokens in _passages(text, encoder):
            rows.append(dict(ordinal=len(rows), page=page, text=passage, tokens=tokens))
    if not rows:
        raise ValueError("O arquivo não contém texto extraível.")
    return rows


async def ingest(db, embeddings, scope, key, title, filename, data, destination_id=None):
    extraction = asyncio.create_task(asyncio.to_thread(extract, filename, data))
    try:
        rows = await asyncio.shield(extraction)
    except asyncio.CancelledError:
        # Retain the caller's upload slot while the extraction thread exits.
        await asyncio.gather(extraction, return_exceptions=True)
        raise
    digest = hashlib.sha256(data).hexdigest()
    fingerprint = json.dumps([FINGERPRINT, embeddings.model, Path(filename).suffix.lower(), destination_id, title], ensure_ascii=False)
    claim = await db.claim_document(scope, key, title, digest, fingerprint, len(rows))
    version_id = claim["version_id"]
    result = {"version_id": str(version_id), "status": claim["status"]}
    if claim["status"] != "processing" or not claim.get("lease"):
        return result

    lease = claim["lease"]
    existing = set(claim["existing"])
    missing = [row for row in rows if row["ordinal"] not in existing]
    embedding_tokens = 0
    try:
        for offset in range(0, len(missing), BATCH_SIZE):
            batch = missing[offset:offset + BATCH_SIZE]
            vectors, usage = await embeddings.embed([row["text"] for row in batch], document_title=title)
            if len(vectors) != len(batch) or any(len(v) != 1536 for v in vectors):
                raise RuntimeError("Formato de embedding incompatível com o índice.")
            reported = usage.get("total_tokens", usage.get("promptTokenCount"))
            embedding_tokens = None if reported is None or embedding_tokens is None else embedding_tokens + reported
            for row, vector in zip(batch, vectors, strict=True):
                row["embedding"] = vector
                row["destination_id"] = destination_id
            await db.save_batch(version_id, lease, batch)
            for row in batch:
                del row["embedding"]
        await db.finish_document(version_id, lease)
    except Exception:
        await db.fail_document(version_id, lease)
        raise
    return {**result, "status": "ready", "chunks": len(rows), "embedding_tokens": embedding_tokens}
