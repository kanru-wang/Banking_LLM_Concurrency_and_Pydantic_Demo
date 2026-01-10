from __future__ import annotations

import argparse
import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from openai import AsyncOpenAI, OpenAI
from tqdm import tqdm

from dummy_data import generate_dummy_conversations
from llm_client import (
    RetryConfig,
    escalation_note_async_result,
    to_pretty_json,
    triage_one_async_result,
    triage_one_sync_result,
)
from rate_limit import SlidingWindowLimiter
from schema import EscalationTeam, IssueCategory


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
    limiter = SlidingWindowLimiter(max_attempts=args.max_attempts_per_window, window_seconds=args.window_seconds)
    retry_cfg = RetryConfig(max_retries=args.max_retries)

    conversations = generate_dummy_conversations(args.samples, seed=args.seed)

    def worker(conv) -> dict[str, Any]:
        out = triage_one_sync_result(
            client=client,
            model=model,
            conversation_id=conv.conversation_id,
            turns=conv.messages,
            limiter=limiter,
            retry_cfg=retry_cfg,
            timeout_s=args.timeout_seconds,
            store=args.store,
        )
        out.setdefault("metrics", {})
        out["metrics"]["model"] = model
        return out

    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        for item in tqdm(ex.map(worker, conversations), total=len(conversations), desc="ThreadPool"):
            results.append(item)
    return results


@dataclass(frozen=True)
class Node:
    name: str
    deps: tuple[str, ...]
    run: Callable[[dict[str, Any]], Awaitable[None]]
    condition: Callable[[dict[str, Any]], bool] | None = None


async def _run_dag(nodes: list[Node], ctx: dict[str, Any]) -> dict[str, Any]:
    node_by_name = {n.name: n for n in nodes}
    pending = set(node_by_name.keys())
    running: dict[str, asyncio.Task] = {}
    done: set[str] = set()

    ctx.setdefault("skipped", [])
    ctx.setdefault("errors", {})

    while pending or running:
        ready = []
        for name in list(pending):
            n = node_by_name[name]
            if any(dep not in done for dep in n.deps):
                continue
            if n.condition is not None and not n.condition(ctx):
                ctx["skipped"].append(name)
                pending.remove(name)
                done.add(name)
                continue
            ready.append(name)

        for name in ready:
            n = node_by_name[name]
            running[name] = asyncio.create_task(n.run(ctx))
            pending.remove(name)

        if not running:
            break

        done_tasks, _ = await asyncio.wait(set(running.values()), return_when=asyncio.FIRST_COMPLETED)
        for t in done_tasks:
            finished_name = None
            for k, v in running.items():
                if v is t:
                    finished_name = k
                    break
            if finished_name is None:
                continue

            try:
                await t
            except Exception as e:
                ctx["errors"][finished_name] = {"type": e.__class__.__name__, "message": str(e)}
            done.add(finished_name)
            del running[finished_name]

    return ctx


def _heuristics(turns: list[dict[str, str]]) -> dict[str, Any]:
    text = " ".join(t["content"] for t in turns).lower()
    last4 = None
    m = re.search(r"ends with\s+(\d{4})", text)
    if m:
        last4 = m.group(1)
    return {
        "mentions_fraud": "fraud" in text,
        "mentions_dispute": "dispute" in text or "don't recognize" in text,
        "mentions_last4": last4 is not None,
    }


async def run_async_dag(args: argparse.Namespace) -> list[dict[str, Any]]:
    model = args.model or _get_default_model()
    client = AsyncOpenAI()
    limiter = SlidingWindowLimiter(max_attempts=args.max_attempts_per_window, window_seconds=args.window_seconds)
    retry_cfg = RetryConfig(max_retries=args.max_retries)
    semaphore = asyncio.Semaphore(args.concurrency)

    conversations = generate_dummy_conversations(args.samples, seed=args.seed)

    pbar = tqdm(total=len(conversations), desc="Async(DAG)", leave=True)
    pbar_lock = asyncio.Lock()

    async def one(conv) -> dict[str, Any]:
        ctx: dict[str, Any] = {
            "conversation_id": conv.conversation_id,
            "turns": conv.messages,
        }

        async def n_heuristics(c: dict[str, Any]) -> None:
            c["heuristics"] = _heuristics(c["turns"])

        async def n_triage_llm(c: dict[str, Any]) -> None:
            c["triage_result"] = await triage_one_async_result(
                client=client,
                model=model,
                conversation_id=c["conversation_id"],
                turns=c["turns"],
                limiter=limiter,
                retry_cfg=retry_cfg,
                timeout_s=args.timeout_seconds,
                store=args.store,
                semaphore=semaphore,
            )

        def needs_escalation(c: dict[str, Any]) -> bool:
            r = c.get("triage_result", {})
            if not r or not r.get("ok"):
                return False
            triage = r.get("triage") or {}
            return bool(triage.get("requires_human"))

        async def n_escalation_note(c: dict[str, Any]) -> None:
            triage = c["triage_result"]["triage"]
            issue_category = IssueCategory(triage["issue_category"])
            escalation_team = EscalationTeam(triage["escalation_team"])
            c["escalation_note_result"] = await escalation_note_async_result(
                client=client,
                model=model,
                conversation_id=c["conversation_id"],
                turns=c["turns"],
                issue_category=issue_category,
                escalation_team=escalation_team,
                limiter=limiter,
                retry_cfg=retry_cfg,
                timeout_s=args.timeout_seconds,
                store=args.store,
                semaphore=semaphore,
            )

        async def n_finalize(c: dict[str, Any]) -> None:
            triage_result = c.get("triage_result")
            note_result = c.get("escalation_note_result")

            ok = bool(triage_result and triage_result.get("ok"))
            error = None
            if not ok:
                error = (triage_result or {}).get("error")
            else:
                if note_result is not None and not note_result.get("ok"):
                    error = note_result.get("error")

            triage_tokens = ((triage_result or {}).get("metrics") or {}).get("total_tokens")
            note_tokens = ((note_result or {}).get("metrics") or {}).get("total_tokens") if note_result else None

            total_tokens = 0
            for v in [triage_tokens, note_tokens]:
                if isinstance(v, int):
                    total_tokens += v

            c["final"] = {
                "conversation_id": c["conversation_id"],
                "ok": ok,
                "triage": (triage_result or {}).get("triage"),
                "escalation_note": (note_result or {}).get("note") if note_result else None,
                "heuristics": c.get("heuristics"),
                "error": error,
                "metrics": {
                    "model": model,
                    "total_tokens": total_tokens,
                    "triage": (triage_result or {}).get("metrics"),
                    "escalation_note": (note_result or {}).get("metrics"),
                },
                "skipped": c.get("skipped", []),
            }

        nodes = [
            Node(name="heuristics", deps=(), run=n_heuristics),
            Node(name="triage_llm", deps=(), run=n_triage_llm),
            Node(name="escalation_note", deps=("triage_llm",), run=n_escalation_note, condition=needs_escalation),
            Node(name="final", deps=("heuristics", "triage_llm", "escalation_note"), run=n_finalize),
        ]

        try:
            await _run_dag(nodes, ctx)
            return ctx["final"]
        finally:
            async with pbar_lock:
                pbar.update(1)

    tasks = [asyncio.create_task(one(c)) for c in conversations]
    results = await asyncio.gather(*tasks)
    pbar.close()
    return results


def main() -> None:
    args = _parse_args()

    if args.mode == "threadpool":
        results = run_threadpool(args)
    else:
        results = asyncio.run(run_async_dag(args))

    print("\n--- Sample outputs (first 3) ---")
    for r in results[:3]:
        print(to_pretty_json(r))
        print()

    n_ok = sum(1 for r in results if r.get("ok"))
    print(f"Done. Processed {len(results)} conversations. ok={n_ok} fail={len(results) - n_ok}")


if __name__ == "__main__":
    main()
