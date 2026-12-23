# LLM Gateway

[![CI](https://github.com/Beast-jr/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Beast-jr/llm-gateway/actions/workflows/ci.yml)
![coverage](https://img.shields.io/badge/coverage-96%25-brightgreen)

A FastAPI service that sits between your app and LLM APIs. It caches repeated questions, limits each user's
daily tokens, falls back to a second provider when the first fails, and reports what it saved.

**Live:** https://llm-gateway-pyvd.onrender.com/docs (needs an API key; the free instance sleeps when idle,
so the first request can take about a minute)

## Features

- **Exact cache (Redis):** the same question again returns the saved answer for 24 hours.
- **Semantic cache (pgvector):** a near-identical rewording can reuse a saved answer.
- **API keys and daily token budgets:** only key hashes are stored; over budget returns 429.
- **Fallback:** Groq first, Gemini if Groq errors, can't connect or hangs, with a circuit breaker.
- **`/stats`:** hit rate, latency, fallbacks, tokens, money spent and saved.
- Caches are per user, so one user's answers are never shown to another.

## How a request flows

```mermaid
flowchart LR
    A[POST /chat] --> B{API key valid?}
    B -- no --> X[401]
    B -- yes --> C{Exact hit in Redis?}
    C -- yes --> R[Return cached answer]
    C -- no --> D{Similar question in pgvector?}
    D -- yes --> R
    D -- no --> E{Budget left?}
    E -- no --> Y[429]
    E -- yes --> F[Groq]
    F -- fails --> G[Gemini]
    F --> S[Save and log]
    G --> S
```

**Stack:** FastAPI, Postgres (Neon) with pgvector, Redis (Upstash), Groq, Gemini, fastembed
(`BAAI/bge-small-en-v1.5`, runs locally), pytest, GitHub Actions, Locust, Render.

## Load test results

Deployed on Render's free tier (Ohio). 5 simulated users for 2 minutes, client in India, 23 December 2026.
**257 requests, 0 failures, about 2 requests per second.**

| Answered by | Requests | Median inside the server | Median seen by the client |
|---|---|---|---|
| Groq | 8 | 334 ms | 680 ms |
| Exact cache | 247 | 2.2 ms | 240 ms |
| Semantic cache | 2 | 58 ms | 300 ms |

- 249 of 257 requests (97%) needed no LLM call.
- Exact hits were about 150x faster than Groq inside the server, and 2.8x faster end to end.
- Estimated cost: $0.0003 spent, $0.0076 saved, at list prices.

**Read these with care:** the test draws from only 10 questions, so the hit rate is far higher than real
traffic would give. It shows the cache path works and how fast it is, not what hit rate to expect. It was a
light load, not a capacity test. Two semantic hits are too few to judge that latency.

## How accurate is the semantic cache?

A wrong cached answer is worse than a cache miss, so the similarity cutoff is strict (0.96), with an extra
check that numbers and years match. It is **not** error-free. On sets of deliberately tricky pairs:

| Pair set | True matches reused | Wrong answers |
|---|---|---|
| Tuning set (47 pairs) | 5 of 17 | 0 |
| Holdout 1 (25 pairs) | 3 of 12 | 1 |
| Holdout 2 (38 pairs) | 6 of 16 | 5 |

Typical failures swap two things ("km to miles" and "miles to km"). Callers can see the reused question in
`matched_question`, or send `"semantic_cache": false`. Full write-up: [eval/cutoff_results.md](eval/cutoff_results.md).

## API

| Route | Auth | Purpose |
|---|---|---|
| `GET /health` | no | Health check |
| `POST /chat` | yes | `{"question": "...", "semantic_cache": true}` |
| `GET /stats?days=7&mine=true` | yes | Numbers only, never question or answer text |

```bash
curl -X POST https://llm-gateway-pyvd.onrender.com/chat \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a load balancer?"}'
```

## Run it locally

Needs Python 3.13, a Postgres database with pgvector, Redis, and Groq and Gemini API keys.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env`:

```
DATABASE_URL=
REDIS_URL=
GROQ_API_KEY=
GEMINI_API_KEY=
GROQ_MODEL=openai/gpt-oss-20b
GEMINI_MODEL=gemini-3.5-flash-lite
```

`REDIS_URL` must allow writes; a read-only token silently disables caching and budgets.

```bash
alembic upgrade head
python -m scripts.create_key --name me --budget 10000
uvicorn api.main:app --reload    # http://127.0.0.1:8000/docs
```

## Tests and load test

```bash
python -m pytest --cov --cov-fail-under=80    # 175 tests; no .env or network services needed

pip install locust
export LOAD_KEY=gw_...                        # PowerShell: $env:LOAD_KEY="gw_..."
locust -f locustfile.py --host https://YOUR-APP.onrender.com --users 5 --spawn-rate 1 --run-time 2m --headless
```

CI runs the tests and an offline migration check on every push; Render deploys after it passes
(see [render.yaml](render.yaml)).

## Known limitations

- If Redis is down or read-only, budgets are not enforced (the gateway lets requests through).
- A budget can be overshot by the request that crosses it, since tokens are known only afterwards.
- Any key holder can see combined `/stats` for all users; there is no admin role yet.
- Gemini answers reused by the semantic cache are priced at the Groq rate.
