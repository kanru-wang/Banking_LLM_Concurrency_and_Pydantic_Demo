from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from openai import AsyncOpenAI, OpenAI
from tqdm import tqdm

from dummy_data import generate_dummy_conversations
from llm_client import (
    RetryConfig,
    to_pretty_json,
    triage_one_async,
    triage_one_sync,
)
from rate_limit import SlidingWindowLimiter


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["threadpool", "async"], default="threadpool")
    p.add_argument("--model", default=None, help="Override model. Default uses OPENAI_MODEL or gpt-4.1-nano")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--max-workers", type=int, default=4, help="ThreadPool workers")
    p.add_argument("--concurrency", type=int, default=4, help="Async concurrency cap via semaphore")

    p.add_argument("--max-attempts-per-window", type=int, default=20)
    p.add_argument("--window-seconds", type=float, default=60.0)

    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--timeout-seconds", type=float, default=30.0)

    p.add_argument("--store", action="store_true", help="Store API responses server-side (default false)")
    return p.parse_args()


def _get_default_model() -> str:
    import os

    return os.getenv("OPENAI_MODEL", "gpt-4.1-nano")


def run_threadpool(args: argparse.Namespace) -> list[dict[str, Any]]:
    model = args.model or _get_default_model()
    client = OpenAI()
    limiter = SlidingWindowLimiter(
        max_attempts=args.max_attempts_per_window,
        window_seconds=args.window_seconds,
    )
    retry_cfg = RetryConfig(
        max_retries=args.max_retries,
    )

    conversations = generate_dummy_conversations(args.samples, seed=args.seed)

    def worker(conv) -> dict[str, Any]:
        triage = triage_one_sync(
            client=client,
            model=model,
            conversation_id=conv.conversation_id,
            turns=conv.messages,
            limiter=limiter,
            retry_cfg=retry_cfg,
            timeout_s=args.timeout_seconds,
            store=args.store,
        )
        return triage.model_dump()

    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        for item in tqdm(ex.map(worker, conversations), total=len(conversations), desc="ThreadPool"):
            results.append(item)
    return results


async def run_async(args: argparse.Namespace) -> list[dict[str, Any]]:
    model = args.model or _get_default_model()
    client = AsyncOpenAI()
    limiter = SlidingWindowLimiter(
        max_attempts=args.max_attempts_per_window,
        window_seconds=args.window_seconds,
    )
    retry_cfg = RetryConfig(
        max_retries=args.max_retries,
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    conversations = generate_dummy_conversations(args.samples, seed=args.seed)

    pbar = tqdm(total=len(conversations), desc="Async", leave=True)
    pbar_lock = asyncio.Lock()

    async def one(conv) -> dict[str, Any]:
        try:
            triage = await triage_one_async(
                client=client,
                model=model,
                conversation_id=conv.conversation_id,
                turns=conv.messages,
                limiter=limiter,
                retry_cfg=retry_cfg,
                timeout_s=args.timeout_seconds,
                store=args.store,
                semaphore=semaphore,
            )
            return triage.model_dump()
        finally:
            async with pbar_lock:
                pbar.update(1)

    tasks = [asyncio.create_task(one(c)) for c in conversations]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    pbar.close()
    return results


def main() -> None:
    args = _parse_args()

    if args.mode == "threadpool":
        results = run_threadpool(args)
    else:
        results = asyncio.run(run_async(args))

    print("\n--- Sample outputs (first 3) ---")
    for r in results[:3]:
        print(to_pretty_json(r))
        print()

    print(f"Done. Processed {len(results)} conversations.")


if __name__ == "__main__":
    main()
