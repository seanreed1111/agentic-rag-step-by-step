# Agentic RAG, one tool at a time

An AI agent that answers questions about a set of contracts by deciding for itself what to look up next, built in eleven small steps for Python developers.

> **Status:** all eleven steps work and are tested with a scripted stand-in for the AI model. No real model has been run yet.

## Why this exists

The usual way to have AI answer questions from company documents is to search once and answer from whatever comes back (retrieval-augmented generation, or RAG). That works for simple look-ups. It fails when the answer is spread over several documents, or when a newer document has quietly replaced an older one, and it fails with a confident answer.

This project builds the alternative step by step. The example is an invented loan whose rules are changed by five amendments. Each step adds one tool, shows what it fixes, and shows what is still wrong. The last steps check the answer against what was actually read, and keep the cost of every question under a limit.

The full explanation is in [the blog post](https://seanreed1111.github.io/blog/agentic-rag-step-by-step/).

## Tech stack at a glance

| Tool | Version | Why |
|---|---|---|
| Python | 3.13 | What everything was run on |
| anthropic | 2.25.0 | The Claude API client, for the optional real model |
| Pydantic, pydantic-settings | 2.14.4, 2.16.4 | Tool inputs, answers and all configuration |
| bm25s | 0.3.18 | Keyword search |
| onnxruntime, tokenizers | 1.32.0, 1.0.1 | Run a small search model on the CPU |
| numpy | 2.6.0 | Compares the search model's vectors |
| httpx2 | 2.18.4 | Downloads the search model once |
| pytest, Ruff, ty | 9.2.0, 0.17.8, 1.5.0 | Tests, lint and format, type checks |
| gitleaks, zizmor | 8.30.1, 1.33.1 | Keep secrets out of the repo, and check the CI workflow |
| beads | 1.5.0 | Issue tracker that lives in the repo |
| uv | 0.11.32 | Installs the exact versions in `uv.lock`; any recent version should do |

## How it works

| File | What it does |
|---|---|
| `corpus/` | Eight invented filings, and a list of them |
| `corpus.py`, `embedder.py`, `search.py` | Cut the filings into chunks and search them by meaning, by keyword, or both |
| `pipelines.py` | Steps 1 to 3: retrieval that code decides |
| `loop.py`, `tools.py` | Steps 4 to 11: the agent loop and its eight tools |
| `evidence.py`, `checks.py` | What the model was shown, and the check that an answer can be traced to it |
| `budget.py`, `wallet.py` | The cost limit for one question, and the daily limits that questions share |
| `standin.py`, `answer_key.py` | The free stand-in for the model, and the ten facts of a complete answer |
| `claude.py` | The real model, behind the same protocol |
| `steps.py`, `drills.py`, `sweep.py` | The three commands below |

The swappable parts sit behind a `typing.Protocol`: `Embedder`, `Search`, `ChatModel`, `Planner`, `User` and `Wallet`.

## Set up and run (WSL or Linux)

You need [uv](https://docs.astral.sh/uv/) and Git. uv installs Python 3.13 by itself if it's missing.

```bash
git clone https://github.com/seanreed1111/agentic-rag-step-by-step
cd agentic-rag-step-by-step
uv sync
uv run steps 1     # any step from 1 to 11; the first run downloads the search model, about 80 MB
uv run steps 11
uv run drills      # the cost figures in the post
uv run sweep       # how often ordinary searches find what the tools find
```

All of that is free and needs no key: a scripted stand-in plays the model. It follows a fixed list of moves, so it shows what the tools, checks and limits do. It says nothing about how well a real model would do.

### With a real model

This costs money on your own Anthropic account. Nobody has run it for the post.

```bash
echo 'ANTHROPIC_API_KEY=your-key-here' > .env
uv run steps 11 --uses-real-model
```

Each question stops before it can pass `RAG_MAX_USD_PER_QUESTION`, $0.50 by default. The two daily limits are used by `uv run drills` and the tests only. The estimate behind that is careful but not a guarantee, so set a spend limit in the Claude Console too.

Every setting is in [`settings.py`](src/agentic_rag/settings.py) and can be changed with a `RAG_` variable in `.env`.

## Testing and CI

```bash
uv run pytest
uv run ruff check && uv run ruff format --check
uv run ty check
```

The tests are free. They run every step, every tool, the checks, the limits, and the real API client against a pretend API.

Every pull request and every push to `main` runs these three, step 11, the cost drills, a gitleaks scan of every commit, and zizmor on the workflow.

## Known limits

- The stand-in's moves are scripted, so the results say nothing about accuracy.
- The daily limits are kept in memory. That is right for one copy of a service. Several copies would each allow the full amount, and need one shared database.
- The check on an answer traces amounts and citations. It can't tell whether a sentence is true.

What may come next is in beads: run `bd bootstrap`, then `bd list`.

## License

[MIT](LICENSE), the invented filings included. The search model, all-MiniLM-L6-v2, isn't stored here and is Apache 2.0.
