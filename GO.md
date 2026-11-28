# fitcheck in Go

A Go port of the candidate agent, alongside the Python version. Standard library only; no SDK.
It reads the same notes, `candidate.json`, `demo/jobs.json`, `evals/questions.json` and env vars.

```bash
make go-test                 # offline unit tests
make go-eval                 # retrieval evals (22/22 on the sample notes, same scores as Python)
make go-match-bench          # candidate-job matching benchmark (25 labeled pairs across 3 candidates)
make go-serve                # candidate agent over A2A on :8787
make go-api                  # candidate agent REST API on :8080
make go-interview            # scripted panel interviews Job 1 and Job 2 over A2A
./build/fitcheck ask --dry-run "Has the candidate mentored engineers?"
```

With `ANTHROPIC_API_KEY` set (shell or `.env`), `ask`, `serve`, `api` and `interview` call Claude.
Set `ANTHROPIC_API_KEY=` (empty) to force no-key mode even when `.env` has a key.

## Layout

| Path | What it is | Python original |
|---|---|---|
| `cmd/fitcheck` | CLI: `ingest`, `ask`, `check`, `eval`, `serve`, `api`, `match-bench`, `interview` | `fitcheck/__main__.py` |
| `internal/config` | env vars, `.env`, `candidate.json` | `fitcheck/config.py` |
| `internal/retrieval` | heading chunker, TF-IDF index, search | `fitcheck/retrieval.py` |
| `internal/answer` | sensitive-topic rule, IDK and gap replies, extractive quotes, Claude answers with citations | `fitcheck/answer.py` |
| `internal/llm` | minimal Messages API client with structured outputs, key check, redacted logs | `fitcheck/llm.py` |
| `internal/a2a` | A2A JSON-RPC server (card, `message/send`, auth, rate limit, log, Lambda adapter) and client | `fitcheck/a2a.py` |
| `internal/api` | Extensible REST HTTP API server (`/api/health`, `/api/candidate`, `/api/ask`, `/api/search`, `/api/match`, `/api/benchmark`) | `demo/server.py` (part) |
| `internal/matching` | Candidate-job matching algorithms, `Matcher` interface, baseline implementation, ranking and 25-pair benchmark harness | `evals/fit/` & `evals/fit_pipeline.py` |
| `internal/evals` | retrieval eval runner, optional `--generate` | `evals/run_evals.py` |
| `internal/panel` | scripted interview panel and rule verdict | `demo/recruiter.py` (part) |

The Go index goes to `build/index-go.json`, in the same format as the Python `build/index.json`.
No-key answers match the Python version word for word on every eval and job question.

## Not ported yet

- Live panel: Claude-written scorecard, the Hiring Manager / Senior Engineer team loop, follow-up probes,
  each agent's read and the split verdict (`demo/recruiter.py`).
- Web demo page and recordings (`demo/server.py`, `demo/web/`).
- `prep` (Obsidian vault import), LangSmith fit-verdict evals (`evals/fit_pipeline.py`, `evals/langsmith_*`).

`llm.Client` is an interface, so tests and evals can swap in a fake model (see `internal/answer/answer_test.go`).
