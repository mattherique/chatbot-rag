"""Compare chat latency with and without an ingestion on a staging service."""
import argparse
import asyncio
import math
import os
import time
from pathlib import Path
from uuid import uuid4

import httpx


async def run(args):
    auth = {"Authorization": "Bearer " + os.environ["RAG_TEST_TOKEN"]}
    async with httpx.AsyncClient(base_url=args.url, headers=auth, timeout=150) as client:
        async def conversation():
            response = await client.post("/sessions")
            response.raise_for_status()
            session = response.json()["session_id"]
            start = time.monotonic()
            response = await client.post(f"/sessions/{session}/turns",
                                         headers={"Idempotency-Key": str(uuid4())},
                                         json={"question": args.question})
            response.raise_for_status()
            return start, time.monotonic()

        async def measure():
            timings = []
            for _ in range(args.rounds):
                timings.extend(await asyncio.gather(*(conversation() for _ in range(args.concurrency))))
            return timings

        def p95(timings):
            durations = sorted(end - start for start, end in timings)
            return durations[math.ceil(len(durations) * .95) - 1]

        baseline = p95(await measure())
        async def upload():
            start = time.monotonic()
            result = await client.post("/documents", params={"key": str(uuid4()), "title": "Carga",
                                      "filename": args.file.name}, content=args.file.read_bytes())
            result.raise_for_status()
            return start, time.monotonic()

        (start, end), timings = await asyncio.gather(upload(), measure())
        overlap = [pair for pair in timings if pair[0] < end and pair[1] > start]
        if len(overlap) < 20:
            raise SystemExit(f"Amostra insuficiente: {len(overlap)} turnos coincidiram com o upload.")
        loaded = p95(overlap)
        print(f"p95 base={baseline:.3f}s com_upload={loaded:.3f}s n={len(overlap)} razão={loaded/baseline:.2f}")
        if loaded > 1.25 * baseline:
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("file", type=Path)
    parser.add_argument("question")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=4)
    asyncio.run(run(parser.parse_args()))
