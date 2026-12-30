> This repository contains a project overview, app source, and requirements.txt. Policy data, indexes, runtime data, and setup scripts are not included. The setup instructions below describe the full local project and may not work with this excerpt.

# Customer Support AI (policy-grounded assistant)

An AI assistant that answers customer questions **only from your company policies**, shows where each answer came from, double-checks itself, and hands anything uncertain to a human agent.

```
customer question
      │
      ▼
 retrieve policy sections  (FAISS vector search)
      │   nothing relevant? ─────────────────────────────┐
      ▼                                                  │
 LLM, forced into a JSON schema  (low temperature)       │
      │   fails / times out? ────────────────────────────┤
      ▼                                                  │
 validate against the policies  (quotes, numbers, confidence)
      │   any check fails? ──────────────────────────────┤
      ▼                                                  ▼
 answer + citations                       ESCALATE → ticket in PostgreSQL → human agent
```

## Quick start (macOS)

```bash
cd ~/Documents/customer-support-ai
bash setup_mac.sh          # installs Python/VS Code/Docker if missing, builds, tests, opens VS Code
```

Activate the VS Code project settings once (they ship in `vscode-config/` and are not auto-installed):

```bash
cp -R vscode-config .vscode
```

Then, in VS Code, press **F5** (it runs "API: FastAPI") and open <http://127.0.0.1:8000>.
Or from a terminal: `.venv/bin/python -m uvicorn app.main:app --reload`.

Without an API key the assistant runs in **offline demo mode** (see [Limitations](#limitations)). For real answers:

1. Create a key at <https://console.anthropic.com> (this is separate from a claude.ai subscription).
2. Put it in `.env`: `ANTHROPIC_API_KEY=sk-ant-...`
3. Restart the server. `/health` now shows `"llm_provider": "anthropic"`.

## How it maps to the 7 steps

| Step | Where | What it does |
| --- | --- | --- |
| 1. Choose the foundation model | `.env` → `LLM_MODEL`, `app/llm.py` | Default `claude-haiku-5-5`: small, fast, cheap, which suits short policy answers. Switch to `claude-sonnet-5-5` / `claude-opus-5-5` for harder reasoning. Check: accuracy on *your* questions, cost per answer, latency (chat feels slow past ~3 s), context length (we send ~4 short policy sections, so any model is enough), and language support. |
| 2. Understand its training | below | A pretrained model knows language, not your policies, and can sound confident while wrong. That's why every answer is grounded in retrieved text. |
| 3. Adapt its behaviour | `app/prompts.py` | A strict system prompt (answer only from excerpts, cite verbatim, never invent numbers, give up when unsure). Try this first; only consider fine-tuning if prompting plateaus. |
| 4. Control sampling | `.env` → `TEMPERATURE=0.1`, `MAX_OUTPUT_TOKENS` | Low temperature = consistent, factual answers. `TOP_P` is only sent if you set it. |
| 5. Structured outputs | `app/schemas.py`, `app/llm.py` | The model must call a tool whose schema is generated from the `LLMAnswer` Pydantic model; the result is re-validated by Pydantic. |
| 6. Validate answers | `app/validator.py` | Plain-code checks: every cited section was retrieved, every quote appears **verbatim** in it, every number in the answer appears in the cited text, confidence ≥ `MIN_CONFIDENCE`. |
| 7. Handle uncertainty | `app/assistant.py` | No relevant policy, model says "can't answer", LLM outage, or failed validation → ticket in the `escalations` table and a polite handoff message. |

**Step 2 in practice.** Models are pretrained on large text corpora, then post-trained to follow instructions. Consequences you can see in this project: (a) they have a training cut-off and know nothing about your policies → retrieval; (b) they can hallucinate fluently → verbatim-quote and number checks; (c) language ability is broad but uneven → the prompt tells the model to reply in the customer's language, while quotes stay in the policy's language so the check still works. Test your own languages (e.g. Hindi) with your real policies before launch.

## Using it

| What | How |
| --- | --- |
| Chat page | <http://127.0.0.1:8000> |
| API docs | <http://127.0.0.1:8000/docs> |
| Ask (API) | `POST /ask` `{"question": "...", "customer_id": "optional"}` |
| Human agent queue | `GET /escalations` (`?status=all`), `POST /escalations/{id}/resolve` |
| Terminal chat | `.venv/bin/python scripts/chat_cli.py` |
| Sample requests in VS Code | open `requests.http` → "Send Request" |

Staff endpoints (`/escalations`, `/reindex`) are open unless you set `ADMIN_TOKEN` in `.env`; then send `X-Admin-Token: <value>`.

### Use your own policies

Replace the files in `data/policies/` (the NovaCart ones are samples). Format: one `# Title`, then one `## Section` per topic. Then `POST /reindex` or run `python scripts/build_index.py`. The index also rebuilds automatically on startup when the files changed.

### PostgreSQL / Docker

```bash
docker compose up --build      # API on :8000, PostgreSQL on 127.0.0.1:5432
```

For local dev without Docker the app uses SQLite (`support.db`). To use Postgres from the VS Code run, start only the database (`docker compose up db`) and set `DATABASE_URL=postgresql+psycopg://support:support@localhost:5432/support` in `.env`.

### Better retrieval (recommended for production)

The default `EMBEDDER=hash` needs no downloads but matches *words*, not *meaning*. For real semantic search:

```bash
.venv/bin/pip install fastembed
# .env:  EMBEDDER=fastembed
.venv/bin/python scripts/inspect_retrieval.py     # check scores, then tune MIN_RETRIEVAL_SCORE
```

## VS Code

Run `cp -R vscode-config .vscode` once, open the folder (`code .`), accept the recommended extensions, and the interpreter (`.venv`) is picked up automatically.
**F5** run/debug the API · **Testing** panel runs pytest · **Terminal → Run Task…** has Setup, Run API, Run tests, Rebuild index, Docker up/down.

## Tests

```bash
.venv/bin/python -m pytest -q
```

29 tests cover chunking, retrieval quality on 30 labelled questions, the validator (each check has a test), the Anthropic wrapper (against a fake client), and the API end to end including hallucinated answers, LLM outages and the admin token.

## Limitations

- **Offline demo mode is not an AI.** `MockLLM` copies the most word-overlapping sentences from the policies. It can pick the wrong sentence and can't paraphrase or follow nuance. It exists so the pipeline runs without a key.
- **Hash retrieval is keyword-based**: on a 30-question test set the right section was in the top 4 in ~97% of cases, but it can't tell on-topic from off-topic by score alone (so the model's "can't answer" and the validator do that job).
- **Not tested here:** `EMBEDDER=fastembed` (model downloads were blocked in the build environment), the `anthropic` provider against the live API (tested with a fake client only), and the Docker image build. The code paths are small, but run them once and watch `/health`.
- If every question escalates after you add an API key, open `GET /escalations`: the `reason` field shows the exact API error (bad key, unknown model name, rejected parameter).
- The number check is deliberately strict; an answer that spells numbers as words skips it. Citations/quotes still apply.
- No rate limiting or customer authentication on `/ask`; `question` text is stored in the database, so mind personal data and retention.
- Tables are created with `create_all`; use Alembic migrations once the schema starts changing.
