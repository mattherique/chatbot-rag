"""Persistence for the RAG domain. All provider I/O happens outside these transactions."""
import json
from contextlib import asynccontextmanager
from uuid import uuid4

from psycopg.types.json import Jsonb


from .models import embedding_model


class DBConflict(Exception):
    pass


class DBNotFound(Exception):
    pass


async def _one(conn, sql, args):
    return await (await conn.execute(sql, args)).fetchone()


async def _all(conn, sql, args):
    return await (await conn.execute(sql, args)).fetchall()


class DB:
    def __init__(self, pool):
        self.pool = pool
        self.embedding_model = embedding_model()

    @asynccontextmanager
    async def _tx(self):
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute("SET LOCAL search_path = pg_catalog, rag, extensions, public")
            yield conn

    async def claim_document(self, scope, key, title, sha, fingerprint, total):
        async with self._tx() as c:
            await c.execute("""INSERT INTO documents(scope,source_key,title) VALUES (%s,%s,%s)
                ON CONFLICT (scope,source_key) DO NOTHING""", (scope,key,title))
            doc = await _one(c, """SELECT id, active_version FROM documents
                WHERE scope=%s AND source_key=%s FOR UPDATE""", (scope,key))
            doc_id = doc["id"]
            await c.execute("""UPDATE document_versions SET status='failed',lease=NULL,
                expires_at=NULL,updated_at=now() WHERE document_id=%s AND status='processing'
                AND expires_at<=now()""", (doc_id,))
            version = await _one(c, """SELECT id,status,total,revision FROM document_versions
                WHERE document_id=%s AND sha=%s AND fingerprint=%s FOR UPDATE""",
                (doc_id,sha,fingerprint))
            if version and version["status"] in ("ready", "superseded"):
                return self._claim(version["id"], version["status"])
            pending = await _one(c, """SELECT id FROM document_versions
                WHERE document_id=%s AND status='processing'""", (doc_id,))
            if pending:
                return self._claim(pending["id"], "busy")
            lease = uuid4()
            if version:
                newer = await _one(c, """SELECT id FROM document_versions
                    WHERE document_id=%s AND revision>%s AND status='ready' LIMIT 1""",
                    (doc_id,version["revision"]))
                if newer:
                    await c.execute("""UPDATE document_versions SET status='superseded',
                        updated_at=now() WHERE id=%s""", (version["id"],))
                    return self._claim(version["id"], "superseded")
                if total != version["total"]:
                    raise DBConflict("Non-deterministic chunk count for this version")
                await c.execute("""UPDATE document_versions SET status='processing',lease=%s,
                    expires_at=now()+interval '5 minutes',updated_at=now() WHERE id=%s""",
                    (lease,version["id"]))
            else:
                version = await _one(c, """INSERT INTO document_versions
                    (document_id,title,sha,fingerprint,total,embedding_model,status,lease,expires_at)
                    VALUES (%s,%s,%s,%s,%s,%s,'processing',%s,now()+interval '5 minutes')
                    RETURNING id""", (doc_id,title,sha,fingerprint,total,self.embedding_model,lease))
            chunks = await _all(c,"SELECT ordinal FROM chunks WHERE version_id=%s", (version["id"],))
            return self._claim(version["id"],"processing",lease,[r["ordinal"] for r in chunks])

    @staticmethod
    def _claim(version_id, status, lease=None, existing=None):
        return dict(version_id=str(version_id), status=status,
                    lease=str(lease) if lease else None, existing=existing or [])

    async def save_batch(self, version_id, lease, rows):
        async with self._tx() as c:
            version = await _one(c, """UPDATE document_versions SET updated_at=now(),
                expires_at=now()+interval '5 minutes' WHERE id=%s AND lease=%s
                AND expires_at>now() RETURNING total""", (version_id,lease))
            if not version:
                raise DBConflict("Ingestion lease expired")
            async with c.cursor() as cur:
                values = []
                for r in rows:
                    if not 0 <= r["ordinal"] < version["total"]:
                        raise DBConflict("Ordinal outside version")
                    page = r.get("page")
                    values.append((version_id,r["ordinal"],r["text"],
                                   str(page) if page is not None else None,r["tokens"],
                                   r.get("destination_id"),json.dumps(r["embedding"], allow_nan=False)))
                await cur.executemany("""INSERT INTO chunks
                    (version_id,ordinal,text,page,tokens,destination_id,embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s::vector)
                    ON CONFLICT (version_id,ordinal) DO NOTHING""",values)

    async def finish_document(self, version_id, lease):
        async with self._tx() as c:
            doc = await _one(c, """SELECT d.id,d.active_version FROM documents d
                JOIN document_versions v ON d.id=v.document_id WHERE v.id=%s FOR UPDATE OF d""",
                (version_id,))
            if not doc:
                raise DBNotFound("Document not found")
            v = await _one(c, """UPDATE document_versions SET status='ready',lease=NULL,
                expires_at=NULL,updated_at=now() WHERE id=%s AND lease=%s AND expires_at>now()
                AND total=(SELECT count(*) FROM chunks WHERE version_id=%s)
                RETURNING title""",(version_id,lease,version_id))
            if not v:
                raise DBConflict("Expired lease or incomplete version")
            if doc["active_version"]:
                await c.execute("""UPDATE document_versions SET status='superseded',updated_at=now()
                    WHERE id=%s""",(doc["active_version"],))
            await c.execute("UPDATE documents SET active_version=%s,title=%s WHERE id=%s",
                            (version_id,v["title"],doc["id"]))

    async def fail_document(self, version_id, lease):
        async with self._tx() as c:
            await c.execute("""UPDATE document_versions SET status='failed',lease=NULL,
                expires_at=NULL,updated_at=now() WHERE id=%s AND lease=%s""",(version_id,lease))

    async def document_status(self, scope, version_id):
        async with self._tx() as c:
            row = await _one(c, """SELECT v.id::text AS version_id,v.status,v.total
                FROM document_versions v JOIN documents d ON d.id=v.document_id
                WHERE v.id=%s AND d.scope=%s""",(version_id,scope))
            if not row:
                raise DBNotFound("Version not found")
            return row

    async def search(self, scopes, vector, k):
        async with self._tx() as c:
            return await _all(c, """SELECT ch.id::text AS id,ch.text,ch.page,d.title,
                d.id::text AS document_id,ch.version_id::text AS version_id,ch.destination_id,
                1-(ch.embedding <=> %s::vector) AS score FROM documents d
                JOIN document_versions v ON v.id=d.active_version
                JOIN chunks ch ON ch.version_id=v.id WHERE d.scope=ANY(%s) AND v.embedding_model=%s
                ORDER BY ch.embedding <=> %s::vector, ch.id LIMIT %s""",
                (json.dumps(vector),list(scopes),self.embedding_model,json.dumps(vector),k))

    async def create_session(self, owner, scope):
        async with self._tx() as c:
            row = await _one(c, """INSERT INTO chat_sessions(owner,scope) VALUES (%s,%s)
                RETURNING id::text AS id""",(owner,scope))
            return row["id"]

    async def claim_turn(self, session, owner, scope, request_id, question):
        async with self._tx() as c:
            s = await _one(c, """SELECT id FROM chat_sessions WHERE id=%s AND owner=%s AND scope=%s
                FOR UPDATE""",(session,owner,scope))
            if not s:
                raise DBNotFound("Session not found")
            await c.execute("""UPDATE chat_turns SET status='failed',lease=NULL,expires_at=NULL,
                updated_at=now() WHERE session_id=%s AND status='processing' AND expires_at<=now()""",
                (session,))
            turn = await _one(c, """SELECT id::text AS id,status,question,result FROM chat_turns
                WHERE session_id=%s AND request_id=%s""",(session,str(request_id)))
            if turn and turn["question"] != question:
                raise DBConflict("Request id already used for another question")
            if turn and turn["status"] == "done":
                return dict(status="done", turn_id=turn["id"], result=turn["result"])
            busy = await _one(c, """SELECT id FROM chat_turns WHERE session_id=%s
                AND status='processing'""",(session,))
            if busy:
                return dict(status="busy", turn_id=str(busy["id"]))
            lease = uuid4()
            row = await _one(c, """INSERT INTO chat_turns
                (session_id,request_id,question,status,lease,expires_at)
                VALUES (%s,%s,%s,'processing',%s,now()+interval '5 minutes')
                ON CONFLICT(session_id,request_id) DO UPDATE SET status='processing',
                lease=EXCLUDED.lease,expires_at=EXCLUDED.expires_at,updated_at=now(),
                seq=DEFAULT RETURNING id::text AS id""",(session,str(request_id),question,lease))
            return dict(status="processing",turn_id=row["id"],lease=str(lease))

    async def history(self, session, limit):
        async with self._tx() as c:
            rows = await _all(c, """SELECT question,result->>'answer' AS answer,result->'sources' AS sources FROM chat_turns
                WHERE session_id=%s AND status='done' ORDER BY seq DESC LIMIT %s""",(session,limit))
            return list(reversed(rows))

    async def finish_turn(self, turn_id, lease, result, usage):
        async with self._tx() as c:
            row = await _one(c, """UPDATE chat_turns SET status='done',result=%s,usage=%s,
                lease=NULL,expires_at=NULL,updated_at=now() WHERE id=%s AND lease=%s
                AND expires_at>now() RETURNING id""",(Jsonb(result),Jsonb(usage),turn_id,lease))
            if not row:
                raise DBConflict("Turn lease expired")

    async def fail_turn(self, turn_id, lease):
        async with self._tx() as c:
            await c.execute("""UPDATE chat_turns SET status='failed',lease=NULL,expires_at=NULL,
                updated_at=now() WHERE id=%s AND lease=%s""",(turn_id,lease))
