import json
import unittest
from unittest.mock import AsyncMock

import httpx

from app.chat import chat
from app.providers import Generator, Embeddings, ProviderError


class ChatTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.db = AsyncMock()
        self.db.claim_turn.return_value = {"status": "processing", "turn_id": "1", "lease": "L"}
        self.db.history.return_value = []
        self.source = {"id": "ref", "title": "Cursos", "text": "Abra Minhas aulas.",
                       "page": 1, "document_id": "doc", "score": 0.9}
        self.db.search.return_value = [self.source]
        self.embeddings = AsyncMock()
        self.embeddings.model = "gemini-embedding-2"
        self.embeddings.embed.return_value = ([[0.1] * 1536], {"total_tokens": 4})
        self.generator = AsyncMock()
        self.generator.model = "gemini-3.5-flash-lite"
        self.generator.count.return_value = 420
        self.generator.generate.return_value = ({"answer": "Abra Minhas aulas.", "sources": ["ref"]}, {})

    async def turn(self, question="Onde encontro minhas aulas?"):
        return await chat(self.db, self.embeddings, self.generator, "s", "aluna", "curso", "key", question, .65)

    async def test_answer_is_saved_with_authorized_source(self):
        result = await self.turn()
        self.assertEqual(result["sources"][0]["document_id"], "doc")
        self.assertEqual(self.db.search.await_args.args[0], ["curso"])
        self.assertEqual(self.db.finish_turn.await_args.args[2], result)

    async def test_replay_avoids_all_provider_calls(self):
        self.db.claim_turn.return_value = {"status": "done", "result": {"turn_id": "old"}}
        self.assertEqual((await self.turn())["turn_id"], "old")
        self.embeddings.embed.assert_not_awaited()
        self.generator.generate.assert_not_awaited()

    async def test_score_filters_before_generation(self):
        self.source["score"] = .64
        self.assertEqual((await self.turn())["status"], "no_context")
        self.generator.generate.assert_not_awaited()

    async def test_unknown_source_is_not_shown(self):
        self.generator.generate.return_value = ({"answer": "Segredo", "sources": ["outro"]}, {})
        self.assertNotIn("Segredo", (await self.turn())["answer"])

    async def test_oversize_skips_generation(self):
        self.generator.count.return_value = 3001
        self.assertEqual((await self.turn())["status"], "clarification")
        self.generator.generate.assert_not_awaited()

    async def test_trim_complete_turn_before_evidence(self):
        self.db.history.return_value = [{"question": "antes", "answer": "obsoleto"}]
        self.generator.count.side_effect = [3001, 3000]
        await self.turn()
        messages = self.generator.generate.await_args.args[0]
        data = json.loads(messages[1]["content"])
        self.assertEqual(data["historico"], [])
        self.assertEqual(data["evidencias"][0]["texto"], self.source["text"])
        self.assertEqual(self.generator.count.await_args.args[0], messages)

    async def test_ambiguous_referent(self):
        self.assertEqual((await self.turn("E onde vejo isso?"))["status"], "clarification")
        self.embeddings.embed.assert_not_awaited()

    async def test_provider_outage_releases_turn(self):
        self.embeddings.embed.side_effect = ProviderError("falha")
        with self.assertRaises(ProviderError):
            await self.turn()
        self.db.fail_turn.assert_awaited_once_with("1", "L")


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_count_payload_and_generation_limits(self):
        calls = []
        def handler(request):
            calls.append((request.url.path, json.loads(request.content)))
            if request.url.path.endswith(":countTokens"):
                return httpx.Response(200, json={"totalTokens": 30})
            return httpx.Response(200, json={"candidates": [{"finishReason": "MAX_TOKENS"}], "usageMetadata": {"candidatesTokenCount": 500}})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://test/v1/") as client:
            provider = Generator(client)
            self.assertEqual(await provider.count([]), 30)
            self.assertEqual(await provider.generate([]), (None, {"input_tokens": 0, "output_tokens": 500}))
        count, generation = (entry[1] for entry in calls)
        self.assertEqual(generation["generationConfig"]["maxOutputTokens"], 500)
        self.assertEqual(count["generateContentRequest"], {"model": "models/gemini-3.5-flash-lite", **generation})

    async def test_bad_embedding_dimension(self):
        def handler(request):
            return httpx.Response(200, json={"embeddings": [{"values": [0.1]}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://test/v1/") as client:
            with self.assertRaises(ProviderError):
                await Embeddings(client).embed(["olá"])

    async def test_gemini_retrieval_formats(self):
        from unittest.mock import patch
        calls = []
        def handler(request):
            body = json.loads(request.content)["requests"]
            calls.extend(body)
            return httpx.Response(200, json={"embeddings": [{"values": [0.1] * 1536} for _ in body]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://test/") as client:
            for model in ("gemini-embedding-2", "gemini-embedding-001"):
                with patch.dict("os.environ", GEMINI_EMBEDDING_MODEL=model):
                    provider = Embeddings(client)
                    await provider.embed(["onde?"])
                    await provider.embed(["a", "b"], document_title="Guia")
        self.assertIn("query: onde?", calls[0]["content"]["parts"][0]["text"])
        self.assertEqual(calls[1]["content"]["parts"][0]["text"], "title: Guia | text: a")
        self.assertEqual(calls[3]["taskType"], "RETRIEVAL_QUERY")
        self.assertEqual(calls[4]["taskType"], "RETRIEVAL_DOCUMENT")
        self.assertTrue(all(c["outputDimensionality"] == 1536 for c in calls))
