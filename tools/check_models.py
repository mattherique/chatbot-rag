"""Exercise the configured embedding and generation models with a short synthetic question."""
import asyncio
import os

import httpx

from app.providers import gemini_client, Embeddings, Generator


async def run():
    async with gemini_client() as client:
        vectors, _ = await Embeddings(client).embed(["Onde vejo as aulas?"])
        generator = Generator(client)
        messages = [{"role": "user", "content": "Responda 'Minhas aulas' e cite a fonte 'guia'."}]
        count = await generator.count(messages)
        if count > 3000:
            raise RuntimeError("Contagem acima do orçamento")
        result, usage = await generator.generate(messages)
        if not result or count != usage["input_tokens"] or usage["output_tokens"] > 500:
            raise RuntimeError("A geração divergiu do contrato de uso")
        print(f"Dimensão={len(vectors[0])} entrada={count} saída={usage['output_tokens']}")


if __name__ == "__main__":
    asyncio.run(run())
