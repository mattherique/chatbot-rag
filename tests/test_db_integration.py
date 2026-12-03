import asyncio
import os
from uuid import uuid4

import pytest
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.db import DB, DBConflict


@pytest.mark.skipif(not os.getenv("RAG_TEST_DATABASE_URL"), reason="requires migrated test PostgreSQL")
def test_publish_retry_and_stale_writer():
    async def run():
        async with AsyncConnectionPool(os.environ["RAG_TEST_DATABASE_URL"], kwargs={"row_factory": dict_row},
                                       min_size=1, max_size=4, open=False) as pool:
            db = DB(pool)
            scope = str(uuid4())
            vector = [0.1] * 1536

            def claim(sha, total):
                return db.claim_document(scope, "key", "Guia", sha, "cfg", total)

            def row(n, text):
                return dict(ordinal=n, text=text, tokens=2, embedding=vector)

            first, second = await asyncio.gather(claim("1", 1), claim("1", 1))
            owner, duplicate = sorted((first, second), key=lambda x: x["status"], reverse=True)
            assert (owner["status"], duplicate["status"]) == ("processing", "busy")
            vid, lease = owner["version_id"], owner["lease"]
            await db.save_batch(vid, lease, [row(0, "anterior")])
            await db.finish_document(vid, lease)
            revision = await claim("2", 2)
            new, old_lease = revision["version_id"], revision["lease"]
            await db.save_batch(new, old_lease, [row(0, "nova página")])
            with pytest.raises(DBConflict):
                await db.finish_document(new, old_lease)
            assert [r["text"] for r in await db.search([scope], vector, 8)] == ["anterior"]
            async with pool.connection() as conn:
                await conn.execute("UPDATE rag.document_versions SET expires_at=now() WHERE id=%s", (new,))
            resumed = await claim("2", 2)
            assert resumed["existing"] == [0]
            with pytest.raises(DBConflict):
                await db.save_batch(new, old_lease, [row(1, "atrasada")])
            await db.save_batch(new, resumed["lease"], [row(1, "segunda página")])
            await db.finish_document(new, resumed["lease"])
            async with pool.connection() as conn:
                await conn.execute("UPDATE rag.document_versions SET embedding_model='text-embedding-3-small' WHERE id=%s", (new,))
            assert await db.search([scope], vector, 8) == []
            async with pool.connection() as conn:
                await conn.execute("UPDATE rag.document_versions SET embedding_model=%s WHERE id=%s", (db.embedding_model, new))
            assert (await claim("1", 1))["status"] == "superseded"
            assert {r["text"] for r in await db.search([scope], vector, 8)} == {"nova página", "segunda página"}

    asyncio.run(run())
