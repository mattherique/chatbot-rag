import asyncio
import os
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID
from dotenv import load_dotenv

import httpx
import jwt
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg import OperationalError
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import BaseModel, Field

from .chat import TurnBusy, chat
from .db import DB, DBConflict, DBNotFound
from .ingestion import ingest
from .providers import gemini_client, Embeddings, Generator, ProviderError

load_dotenv()

@asynccontextmanager
async def lifespan(app):
    env = os.environ
    app.state.jwt_key = env["RAG_JWT_SECRET"]
    if len(app.state.jwt_key.encode()) < 32:
        raise ValueError("RAG_JWT_SECRET requires at least 32 bytes")
    app.state.threshold = float(env["RAG_MIN_SCORE"])
    if not -1 <= app.state.threshold <= 1:
        raise ValueError("RAG_MIN_SCORE must be a cosine similarity")
    async with AsyncConnectionPool(env["DATABASE_URL"], min_size=1, max_size=4,
                                   timeout=4, open=False, kwargs={"row_factory": dict_row}) as pool:
        await pool.wait(timeout=15)
        async with gemini_client() as client:
            app.state.db = DB(pool)
            app.state.embeddings = Embeddings(client)
            app.state.generator = Generator(client)
            app.state.upload = asyncio.Lock()
            yield


app = FastAPI(lifespan=lifespan)
bearer = HTTPBearer()
logger = logging.getLogger("uvicorn.error")


@app.middleware("http")
async def measure_http(request, call_next):
    start = time.monotonic()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        logger.info("rag_http route=%s status=%s elapsed_ms=%.1f", getattr(route, "path", "unknown"),
                    status, 1000 * (time.monotonic() - start))


def identity(request: Request, auth: Annotated[HTTPAuthorizationCredentials, Depends(bearer)]):
    try:
        claims = jwt.decode(auth.credentials, request.app.state.jwt_key, algorithms=["HS256"],
                            issuer="learning-platform", audience="rag",
                            options={"require": ["sub", "scope", "exp"]})
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Credencial inválida ou expirada") from None
    if not isinstance(claims["scope"], str) or not claims["scope"].strip():
        raise HTTPException(403, "Escopo inválido")
    return claims


Principal = Annotated[dict, Depends(identity)]


@app.exception_handler(DBNotFound)
async def missing(request, error):
    return JSONResponse({"detail": "Registro indisponível"}, status_code=404)


@app.exception_handler(DBConflict)
@app.exception_handler(TurnBusy)
async def conflict(request, error):
    return JSONResponse({"detail": "Operação em conflito"}, status_code=409)


@app.exception_handler(ProviderError)
@app.exception_handler(OperationalError)
@app.exception_handler(PoolTimeout)
async def unavailable(request, error):
    return JSONResponse({"detail": "Serviço temporariamente indisponível"}, status_code=503)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/documents")
async def upload(request: Request, claims: Principal, key: str = Query(min_length=1, max_length=200),
                 title: str = Query(min_length=1, max_length=300),
                 filename: str = Query(min_length=1, max_length=250),
                 destination_id: str | None = Query(None, pattern=r"^[A-Za-z0-9_-]{1,120}$")):
    if claims.get("rag_admin") is not True:
        raise HTTPException(403, "Permissão administrativa necessária")
    state = request.app.state
    if state.upload.locked():
        raise HTTPException(429, "Ingestão em andamento", headers={"Retry-After": "5"})
    async with state.upload:
        data = bytearray()
        try:
            async with asyncio.timeout(120):
                async for block in request.stream():
                    if len(data) + len(block) > 8 * 1024 * 1024:
                        raise HTTPException(413, "Máximo de 8 MiB por arquivo")
                    data.extend(block)
                result = await ingest(state.db, state.embeddings, claims["scope"], key, title, filename, bytes(data), destination_id=destination_id)
        except TimeoutError:
            raise HTTPException(503, "Tempo de ingestão excedido") from None
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        return JSONResponse(result, status_code=409 if result["status"] == "busy" else 200)


@app.get("/documents/versions/{version_id}")
async def document_state(request: Request, claims: Principal, version_id: UUID):
    if claims.get("rag_admin") is not True:
        raise HTTPException(403, "Permissão administrativa necessária")
    return await request.app.state.db.document_status(claims["scope"], str(version_id))


@app.post("/sessions", status_code=201)
async def session(request: Request, claims: Principal):
    return {"session_id": await request.app.state.db.create_session(claims["sub"], claims["scope"])}


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=16000)


@app.post("/sessions/{session_id}/turns")
async def turn(request: Request, session_id: UUID, body: Question, claims: Principal,
               request_id: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=180)]):
    state = request.app.state
    if not body.question.strip():
        raise HTTPException(422, "Pergunta vazia")
    return await chat(state.db, state.embeddings, state.generator, str(session_id), claims["sub"],
                      claims["scope"], request_id, body.question, state.threshold)
