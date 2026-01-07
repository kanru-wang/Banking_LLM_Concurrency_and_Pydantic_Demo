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

Example output:

    {
      "conversation_id": "conv_003",
      "product": "credit_card",
      "issue_category": "card_dispute",
      "card_last4": "3286",
      "urgency": 3,
      "sentiment": "frustrated",
      "issue_detail": "Unrecognized charge of $79.99 for 'STREAM+' on statement.",
      "summary": "Customer reports unrecognized charge; dispute will be lodged.",
      "recommended_action": "raise_dispute",
      "requires_human": true,
      "escalation_team": "cards",
      "pii_present": false,
      "evidence_snippets": [
        "There is a charge I don't recognize on my statement",
        "Yes. I never subscribed to that. Card ends with 3286",
        "I'll raise a dispute and issue a new card"
      ],
      "next_steps": [
        {
          "step": "Lodge dispute for the charge.",
          "owner": "bank"
        },
        {
          "step": "Send new card to customer.",
          "owner": "bank"
        }
      ]
    }

---

## When to prefer ThreadPool vs async

### I/O-bound
An API call is mostly waiting on the network (send request → wait → receive response). Our CPU is idle during the wait.
I/O-bound means the time is dominated by waiting for input/output (network, disk), not crunching numbers.
Both of the following methods are help for LLM API calling which is I/O-bound.

### ThreadPoolExecutor.map (threads)
Use this when:
- We want simplicity: “map inputs → get results”
- Concurrency is modest (e.g., a few to a few dozen in-flight calls)
- At low concurrency, async’s “lower overhead” advantage isn’t very noticeable, so simplicity usually wins.

How it works:
- Each call runs in a separate OS thread. The Operating System gives multiple independent “workers” inside the same process.
- While one thread is waiting for the API, other threads can also wait on their own calls.
- Threads have overhead (memory + OS scheduling), so using very high thread counts can get heavy.

### asyncio.gather (async)
Use this when:
- We need many (say 50–500) in-flight requests (sent but hasn’t finished) and want that without creating lots of OS threads (async can handle many concurrent I/O waits with fewer threads).
- We are building an async app (FastAPI/Starlette/etc.)
- We want natural “per-task backoff”: one task sleeps, others keep running

How it works:
- Instead of “many OS threads each waiting”, we can have many tasks managed by one thread (or a small number of threads), where a event loop decides which task gets CPU time next.
- Each task “pauses” at `await` while it’s waiting for network I/O, letting other tasks run.

---

## Code structure

- `src/llm_client.py`:
  - Same task, two calling styles (threadpool vs async)
  - Per-task exponential backoff retry
- `src/rate_limit.py`:
  - `acquire()` asks permission to make ONE API attempt now.
  - Each timestamp in the Sliding-window deque means an attempt happened at time T.
  - Removing old timestamp means attempts older than the last window_seconds are no longer count toward attempts_per_window.
  - If we haven’t used up our quota of attempts in the last window, record an attempt and then call. Otherwise, sleep until the oldest recorded attempt falls out of the window, then try again.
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
