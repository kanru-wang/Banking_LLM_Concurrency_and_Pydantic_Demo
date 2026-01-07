from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI, OpenAI
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from rate_limit import SlidingWindowLimiter
from schema import ConversationTriage


@dataclass(frozen=True)
class RetryConfig:
    max_retries: int = 5
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    _SYSTEM_PROMPT = """You are a retail-banking support triage assistant.
    Extract a structured triage record from the conversation.

    Hard requirements (must follow exactly):
    - Output must conform to the provided schema: use EXACT enum values, include all required fields, and keep within min/max list sizes and value ranges.
    - Do NOT output any personal identifying info (address, DOB, full name, full account number, etc.).
      If present in the conversation, set pii_present=true, but never copy it into any field.

    Field rules:
    - conversation_id must be like conv_001 and match the provided conversation_id.
    - card_last4 must be 4 digits if mentioned, otherwise 'NA'.
    - urgency must be an integer 1-5.
    - evidence_snippets must be 1-3 short verbatim snippets from the conversation (<=80 chars each).
    - next_steps must be 2-4 items; each item has:
      - owner exactly 'bank' or 'customer'
      - step is short and actionable.

    Cross-field consistency rules (important):
    1) recommended_action must be compatible with issue_category:
       login_access -> {reset_password, unlock_account, check_2fa_device}
       card_dispute -> {raise_dispute, provide_statement}
       card_declined -> {unblock_card, block_card_and_replace}
       fee_question -> {refund_fee_review, explain_interest_and_options}
       interest_rate -> {explain_interest_and_options, rate_review_request}
       transfer_failed -> {investigate_transfer, retry_transfer_steps}
       suspected_fraud -> {fraud_team_escalation, block_card_immediately}
       statement_request -> {provide_statement, resend_statement}
       repayment_issue -> {repayment_plan_options, payment_deferral_request}
       account_closure -> {close_account_process, retention_offer_discuss}

    2) requires_human and escalation_team must match:
       - If requires_human=true, escalation_team must NOT be 'none'.
       - If requires_human=false, escalation_team must be 'none'.

    3) issue_category -> escalation_team routing (many-to-many):
       login_access -> {digital_banking}
       transfer_failed -> {digital_banking}
       statement_request -> {digital_banking, cards}
       fee_question -> {digital_banking}
       interest_rate -> {loans, digital_banking}
       repayment_issue -> {loans, retention}
       account_closure -> {retention, digital_banking}
       card_dispute -> {cards, fraud}
       card_declined -> {cards, fraud, digital_banking}
       suspected_fraud -> {fraud}

    Hard policy:
    - If issue_category=suspected_fraud, requires_human must be true and escalation_team must be 'fraud'.

    Plausibility:
    - If urgency=5, sentiment must not be 'calm'.

    Return only the structured output."""


def _compute_backoff_s(retry_index: int, base_delay_s: float, max_delay_s: float) -> float:
    delay = min(max_delay_s, base_delay_s * (2 ** retry_index))
    jitter = random.uniform(0.0, 0.25 * delay)
    return delay + jitter


def _format_conversation_for_user(conversation_id: str, turns: list[dict[str, str]]) -> str:
    lines = [f"conversation_id: {conversation_id}"]
    lines.append("conversation:")
    for t in turns:
        role = t["role"].strip().lower()
        content = t["content"].strip()
        if role not in {"customer", "agent"}:
            role = "customer"
        lines.append(f"{role.title()}: {content}")
    return "\n".join(lines)




def triage_one_sync(
        client: OpenAI,
        model: str,
        conversation_id: str,
        turns: list[dict[str, str]],
        limiter: SlidingWindowLimiter,
        retry_cfg: RetryConfig,
        timeout_s: float,
        store: bool,
        _SYSTEM_PROMPT=RetryConfig._SYSTEM_PROMPT
) -> ConversationTriage:
    user_text = _format_conversation_for_user(conversation_id, turns)

    last_err: Exception | None = None
    for attempt in range(retry_cfg.max_retries + 1):
        limiter.acquire()
        try:
            response = client.responses.parse(
                model=model,
                input=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                ],
                text_format=ConversationTriage,
                store=store,
                timeout=timeout_s,
            )
            return response.output_parsed
        except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as e:
            last_err = e
            if attempt >= retry_cfg.max_retries:
                raise
            time.sleep(_compute_backoff_s(attempt, retry_cfg.base_delay_s, retry_cfg.max_delay_s))
        except Exception as e:
            # Pydantic validation error or unexpected format can show up here.
            last_err = e
            if attempt >= retry_cfg.max_retries:
                raise
            time.sleep(_compute_backoff_s(attempt, retry_cfg.base_delay_s, retry_cfg.max_delay_s))

    raise RuntimeError(f"Unreachable. Last error: {last_err}")


async def triage_one_async(
        client: AsyncOpenAI,
        model: str,
        conversation_id: str,
        turns: list[dict[str, str]],
        limiter: SlidingWindowLimiter,
        retry_cfg: RetryConfig,
        timeout_s: float,
        store: bool,
        semaphore: asyncio.Semaphore,
        _SYSTEM_PROMPT=RetryConfig._SYSTEM_PROMPT
) -> ConversationTriage:
    user_text = _format_conversation_for_user(conversation_id, turns)

    last_err: Exception | None = None
    for attempt in range(retry_cfg.max_retries + 1):
        try:
            async with semaphore:
                await limiter.acquire_async()
                response = await client.responses.parse(
                    model=model,
                    input=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": user_text},
                    ],
                    text_format=ConversationTriage,
                    store=store,
                    timeout=timeout_s,
                )
            return response.output_parsed
        except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as e:
            last_err = e
            if attempt >= retry_cfg.max_retries:
                raise
            await asyncio.sleep(_compute_backoff_s(attempt, retry_cfg.base_delay_s, retry_cfg.max_delay_s))
        except Exception as e:
            last_err = e
            if attempt >= retry_cfg.max_retries:
                raise
            await asyncio.sleep(_compute_backoff_s(attempt, retry_cfg.base_delay_s, retry_cfg.max_delay_s))

    raise RuntimeError(f"Unreachable. Last error: {last_err}")


def to_pretty_json(obj: Any) -> str:
    if isinstance(obj, ConversationTriage):
        data = obj.model_dump()
    else:
        data = obj
    return json.dumps(data, ensure_ascii=False, indent=2)
