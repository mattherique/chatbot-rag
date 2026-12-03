"""Evaluate one frozen corpus and scope. Run with python -m tools.evaluate."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import jwt
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.db import DB
from app.providers import gemini_client, Embeddings


def load_cases(data):
    cases = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            question = row["question"]
            if not isinstance(question, str) or not question.strip():
                raise ValueError("question")
            expected = row["expected_document_id"]
            if expected is not None:
                expected = str(UUID(expected))
            cases.append((number, question, expected))
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"Linha {number} inválida. Verifique question e expected_document_id.") from exc
    if not any(c[2] for c in cases) or not any(c[2] is None for c in cases):
        raise ValueError("Inclua perguntas com fonte esperada e perguntas sem cobertura.")
    return cases


async def evaluate(cases, db, embeddings, api, scope):
    results = []
    for number, question, expected in cases:
        session = await api.post("sessions")
        session.raise_for_status()
        sid = session.json()["session_id"]
        vectors, _ = await embeddings.embed([question])
        rows = await db.search([scope], vectors[0], 8)
        response = await api.post(f"sessions/{sid}/turns", json={"question": question},
                                  headers={"Idempotency-Key": str(uuid4())})
        response.raise_for_status()
        reply = response.json()
        retrieved = [row["document_id"] for row in rows]
        results.append({"line": number, "expected_document_id": expected,
                        "retrieved": retrieved, "version_ids": [row["version_id"] for row in rows],
                        "hit": expected in retrieved if expected else None,
                        "status": reply["status"], "turn_id": reply["turn_id"],
                        "cited": [source["document_id"] for source in reply["sources"]]})
    answerable = [r for r in results if r["expected_document_id"]]
    uncovered = [r for r in results if r["expected_document_id"] is None]
    return {"answerable": len(answerable), "uncovered": len(uncovered),
            "hit_at_8": sum(r["hit"] for r in answerable) / len(answerable),
            "abstention_rate": sum(r["status"] in {"no_context", "clarification"} and not r["cited"]
                                   for r in uncovered) / len(uncovered),
            "cases": results}


async def run(path, url):
    data = path.read_bytes()
    cases = load_cases(data)
    token = os.environ["RAG_EVAL_TOKEN"]
    claims = jwt.decode(token, os.environ["RAG_JWT_SECRET"], algorithms=["HS256"],
                        audience="rag", issuer="learning-platform",
                        options={"require": ["scope", "sub", "exp"]})
    async with (
        AsyncConnectionPool(os.environ["DATABASE_URL"], min_size=1, max_size=1,
                            kwargs={"row_factory": dict_row}, open=False) as pool,
        httpx.AsyncClient(base_url=url.rstrip("/") + "/", timeout=90,
                          headers={"Authorization": f"Bearer {token}"}) as api,
        gemini_client() as provider,
    ):
        report = await evaluate(cases, DB(pool), Embeddings(provider), api, claims["scope"])
    report["dataset_sha256"] = hashlib.sha256(data).hexdigest()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["hit_at_8"] >= .90 and report["abstention_rate"] == 1 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--api", required=True, help="Base HTTP(S) do mesmo serviço/DB de homologação.")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args.dataset, args.api)))
