"""Gemini REST adapters. The HTTP client owns credentials, timeouts and pooling."""
import json
import math
import os

import httpx


from .models import GENERATION_MODEL, embedding_model


def gemini_client():
    return httpx.AsyncClient(base_url="https://generativelanguage.googleapis.com/v1beta/",
                             headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                             timeout=httpx.Timeout(30, connect=5))


class ProviderError(RuntimeError):
    pass


async def _request(client, path, payload):
    try:
        response = await client.post(path, json=payload)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Expected an object")
        return data
    except (ValueError, httpx.HTTPError) as exc:
        raise ProviderError("Provedor temporariamente indisponível.") from exc


class Embeddings:
    def __init__(self, client):
        self.client = client
        self.model = embedding_model()

    async def embed(self, texts, *, document_title=None):
        resource = "models/" + self.model
        requests = []
        for text in texts:
            request = {"model": resource, "outputDimensionality": 1536}
            if self.model == "gemini-embedding-2":
                if document_title is None:
                    text = "task: question answering | query: " + text
                else:
                    text = f"title: {document_title} | text: {text}"
            elif document_title is None:
                request["taskType"] = "RETRIEVAL_QUERY"
            else:
                request.update(taskType="RETRIEVAL_DOCUMENT", title=document_title)
            request["content"] = {"parts": [{"text": text}]}
            requests.append(request)
        data = await _request(self.client, resource + ":batchEmbedContents", {"requests": requests})
        try:
            vectors = [item["values"] for item in data["embeddings"]]
            if len(vectors) != len(texts) or any(
                len(v) != 1536 or not any(v) or not all(math.isfinite(x) for x in v) for v in vectors
            ):
                raise ValueError("Invalid embedding batch")
            return vectors, data.get("usageMetadata", {})
        except (TypeError, ValueError, KeyError) as exc:
            raise ProviderError("Resposta inválida do provedor de embeddings.") from exc


class Generator:
    model = GENERATION_MODEL

    def __init__(self, client):
        self.client = client

    def _payload(self, messages):
        schema = {"type": "object", "properties": {"answer": {"type": "string"},
                  "sources": {"type": "array", "items": {"type": "string"}}},
                  "required": ["answer", "sources"]}
        contents = [{"role": "user", "parts": [{"text": m["content"]}]} for m in messages if m["role"] == "user"]
        payload = {"contents": contents, "generationConfig": {
            "maxOutputTokens": 500, "responseMimeType": "application/json", "responseJsonSchema": schema,
            "thinkingConfig": {"thinkingLevel": "MINIMAL"}}}
        instructions = [{"text": m["content"]} for m in messages if m["role"] == "developer"]
        if instructions:
            payload["systemInstruction"] = {"parts": instructions}
        return payload

    async def count(self, messages):
        resource = "models/" + self.model
        data = await _request(self.client, resource + ":countTokens", {
            "generateContentRequest": {"model": resource, **self._payload(messages)}})
        count = data.get("totalTokens")
        if type(count) is not int or count <= 0:
            raise ProviderError("Contagem de tokens indisponível.")
        return count

    async def generate(self, messages):
        data = await _request(self.client, "models/" + self.model + ":generateContent", self._payload(messages))
        meta = data.get("usageMetadata", {})
        usage = {"input_tokens": meta.get("promptTokenCount", 0),
                 "output_tokens": meta.get("candidatesTokenCount", 0) + meta.get("thoughtsTokenCount", 0)}
        for candidate in data.get("candidates", []):
            if candidate.get("finishReason") == "STOP":
                parts = candidate.get("content", {}).get("parts", [])
                try:
                    return json.loads("".join(p.get("text", "") for p in parts if not p.get("thought"))), usage
                except ValueError:
                    break
        return None, usage
