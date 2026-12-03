import json
import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.skipif(not os.getenv("RAG_TEST_DATABASE_URL"), reason="requires migrated test PostgreSQL")
def test_upload_answer_replay_access_and_abstention(monkeypatch):
    secret = "integration-test-" * 3
    monkeypatch.setenv("DATABASE_URL", os.environ["RAG_TEST_DATABASE_URL"])
    monkeypatch.setenv("RAG_JWT_SECRET", secret)
    monkeypatch.setenv("GEMINI_API_KEY", "mock")
    monkeypatch.setenv("RAG_MIN_SCORE", "0.5")
    scope = str(uuid4())

    def headers(owner, area, admin=False):
        token = jwt.encode(dict(sub=owner, scope=area, rag_admin=admin, aud="rag",
                                iss="learning-platform", exp=datetime.now(timezone.utc) + timedelta(minutes=5)), secret)
        return {"Authorization": "Bearer " + token}

    class Models:
        model = "integration-test"
        embedded = 0
        generated = 0

        async def embed(self, texts, *, document_title=None):
            self.embedded += len(texts)
            return [[1.] + [0.] * 1535 for _ in texts], {"total_tokens": len(texts)}

        async def count(self, messages):
            return 200

        async def generate(self, messages):
            self.generated += 1
            source = json.loads(messages[-1]["content"])["evidencias"][0]["id"]
            return {"answer": "Abra Minhas aulas.", "sources": [source]}, {}

    with TestClient(app) as client:
        models = Models()
        app.state.embeddings = app.state.generator = models
        admin = headers("editor", scope, True)
        aluno = headers("aluno", scope)
        file = dict(params=dict(key="aulas", title="Ajuda", filename="guia.txt", destination_id="minhas_aulas"),
                    content="Abra Minhas aulas.".encode())
        assert client.post("/documents", headers=aluno, **file).status_code == 403
        upload = client.post("/documents", headers=admin, **file)
        assert upload.status_code == 200, upload.text
        assert client.post("/documents", headers=admin, **file).json()["version_id"] == upload.json()["version_id"]
        assert models.embedded == 1
        session = client.post("/sessions", headers=aluno).json()["session_id"]
        path = f"/sessions/{session}/turns"
        body = dict(json={"question": "Onde vejo as aulas?"})
        auth = {**aluno, "Idempotency-Key": "request1"}
        reply = client.post(path, headers=auth, **body)
        assert reply.status_code == 200, reply.text
        assert reply.json()["sources"][0]["destination_id"] == "minhas_aulas"
        assert client.post(path, headers=auth, **body).json() == reply.json()
        other = {**headers("outro", str(uuid4())), "Idempotency-Key": "request2"}
        assert client.post(path, headers=other, **body).status_code == 404
        other_session = client.post("/sessions", headers=other).json()["session_id"]
        result = client.post(f"/sessions/{other_session}/turns", headers=other, **body)
        assert result.json()["status"] == "no_context"
        assert models.generated == 1
