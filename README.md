# Banking LLM Concurrency and Pydantic Demo

A tiny demo repo that calls the OpenAI API using two interchangeable calling styles:

1) ThreadPoolExecutor.map (sync, threads)
2) asyncio.gather (async, single event-loop + `asyncio.Semaphore` concurrency cap)

Both modes share:
- Exponential-backoff retries (rate limits / timeouts / transient connection/server errors)
- A sliding-window attempt limiter that counts all attempts including retries
- Independent backoff per task (one task sleeping doesn't block others)
- A non-trivial Pydantic schema + validators, parsed via Structured Outputs

The demo generates dummy retail-banking webchat conversations and asks the model to return a structured triage object.

For demo purposes, the Async mode has two more tasks than ThreadPool: Preparing escalation note, and heuristic check.

Example output for the Async mode:

    {
      "conversation_id": "conv_003",
      "ok": true,
      "triage": {
        "conversation_id": "conv_003",
        "product": "credit_card",
        "issue_category": "card_dispute",
        "card_last4": "3286",
        "urgency": 3,
        "sentiment": "calm",
        "issue_detail": "Unrecognized charge of $79.99 'STREAM+' on statement.",
        "summary": "Customer reports unrecognized charge, dispute will be lodged.",
        "recommended_action": "raise_dispute",
        "requires_human": true,
        "escalation_team": "cards",
        "pii_present": false,
        "evidence_snippets": [
          "Charge of $79.99 'STREAM+' on statement",
          "Customer never subscribed to that",
          "Card ends with 3286"
        ],
        "next_steps": [
          {
            "step": "Lodge dispute and order new card.",
            "owner": "bank"
          },
          {
            "step": "Notify customer about dispute process.",
            "owner": "bank"
          }
        ]
      },
      "escalation_note": {
        "conversation_id": "conv_003",
        "escalation_team": "cards",
        "issue_category": "card_dispute",
        "note": "Unrecognized charge of $79.99 'STREAM+'. Dispute to be lodged and new card issued. Please expedite process."
      },
      "heuristics": {
        "mentions_fraud": false,
        "mentions_dispute": true,
        "mentions_last4": true
      },
      "error": null,
      "metrics": {
        "model": "gpt-4.1-nano",
        "total_tokens": 2017,
        "triage": {
          "attempts": 1,
          "retries": 0,
          "api_latency_s": 1.8004,
          "total_tokens": 1627
        },
        "escalation_note": {
          "attempts": 1,
          "total_tokens": 390
        }
      },
      "skipped": []
    }

---

## When to prefer ThreadPool vs Async

### I/O-bound
An API call is mostly waiting on the network (send request → wait → receive response). Our CPU is idle during the wait.
I/O-bound means the time is dominated by waiting for input/output (network, disk), not crunching numbers.
Both of the following methods are help for LLM API calling which is I/O-bound.

### ThreadPoolExecutor.map
Use this when:
- We want simplicity: “map inputs → get results”.
- Concurrency is modest (e.g., a few to a few dozen in-flight calls).
- At low concurrency, async’s “lower overhead” advantage isn’t very noticeable, so simplicity usually wins.

How it works:
- Each call runs in a separate OS thread. The Operating System gives multiple independent “workers” inside the same process.
- While one thread is waiting for the API, other threads can also wait on their own calls.
- Threads have overhead (memory + OS scheduling), so using very high thread counts can get heavy.

### asyncio.gather
Use this when:
- We need many (say 50–500) in-flight requests (sent but hasn’t finished) and want that without creating lots of OS threads (async can handle many concurrent I/O waits with fewer threads).
- We are building an async app (FastAPI/Starlette/etc.).
- We want natural “per-task backoff”: one task sleeps, others keep running.
- We want to skip the downstream step when some conditions aren’t met (therefore save time) <- Enabled with DAG pipeline
- We want to avoid saving intermediate-result for multi-step tasks <- Enabled with DAG pipeline
- Notice that DAG pipelines are also possible for ThreadPool.

How it works:
- Instead of “many OS threads each waiting”, we can have many tasks managed by one thread (or a small number of threads), where a event loop decides which task gets CPU time next.
- Each task “pauses” at `await` while it’s waiting for network I/O, letting other tasks run.

---

## Code structure

- `src/llm_client.py`:
  - Same task, two calling styles (threadpool vs async)
  - Per-task exponential backoff retry
  - Sending the Pydantic schema as an API parameter `text_format=ConversationTriage`
- `src/rate_limit.py`:
  - `acquire() / acquire_async()` asks permission to make ONE API attempt now.
  - Each timestamp in the Sliding-window deque means an attempt happened at time T.
  - Removing old timestamp means attempts older than the last window_seconds are no longer count toward attempts_per_window (the current window).
  - If we haven’t used up our quota of attempts in the last window, record an attempt and then proceed calling. Otherwise, sleep until the oldest recorded attempt falls out of the window, then try again.
- `src/schema.py`:
  - Pydantic constraints + cross-field validation
  - Use Pydantic `Enum` class for multiple chose task; use Pydantic `Annotated[...]` for length limits, regex pattern, numeric bounds, list size bounds.
  - The Pydantic JSON schema is sent as a separate API parameter, not as part of the conversation text. In this repo, it is done by `text_format=ConversationTriage`.
  - Cross-field validation is enforced by retrying.

---

## Setup

Run commands in the folder that contains `requirements.txt` and the `src\` folder.

### 1) Create and activate a venv (Windows CMD)

```
cd YOUR_PATH\banking_llm_concurrency
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

---

## Configure API key (Windows CMD)

Set env vars for the current CMD session:

```
set OPENAI_API_KEY=sk-...
set OPENAI_MODEL=gpt-4.1-nano
python -c "import os; print(os.getenv('OPENAI_API_KEY'))"
```

---

## Run

### ThreadPool mode

```
python src\run_demo.py --mode threadpool --samples 8
```

### Async mode (with concurrency cap)

```
python src\run_demo.py --mode async --samples 8 --concurrency 4
```
