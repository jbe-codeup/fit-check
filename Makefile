PY ?= python3
# Folder of Markdown notes about the candidate. Default: the fictional sample candidate.
NOTES ?= sample_notes
export FITCHECK_NOTES = $(NOTES)


.PHONY: go-build go-test go-eval go-serve go-api go-match-bench go-interview
.PHONY: check demo demo-cli serve ingest eval eval-live eval-fit eval-dataset eval-experiment test

demo:            ## open the two-job interview page (no key = mock mode)
	$(PY) -m fitcheck demo

check:           ## one-line check that the key, model and anthropic package work (live mode)
	$(PY) -m fitcheck check

demo-cli:        ## same interviews, printed in the terminal
	$(PY) -m fitcheck demo --cli both

serve:           ## run only the candidate agent (A2A) on :8787
	$(PY) -m fitcheck serve

ingest:          ## rebuild build/index.json from $(NOTES)
	$(PY) -m fitcheck ingest

eval:            ## retrieval evals, no key needed
	$(PY) -m fitcheck eval

eval-live:       ## also run answer generation (uses ANTHROPIC_API_KEY)
	$(PY) -m fitcheck eval --generate

eval-fit:        ## fit-verdict evals on 25 labelled pairs, locally (mock mode without a key)
	$(PY) -m evals.langsmith_experiment --dry-run $(ARGS)

eval-dataset:    ## upload evals/fit/pairs.json to LangSmith (LANGSMITH_API_KEY); safe to re-run
	$(PY) -m evals.langsmith_dataset $(ARGS)

eval-experiment: ## run the fit-verdict experiment in LangSmith, e.g. ARGS="--model claude-sonnet-5-5"
	$(PY) -m evals.langsmith_experiment $(ARGS)

test:            ## offline unit tests (always use the sample notes)
	FITCHECK_NOTES=sample_notes $(PY) -m unittest discover -s tests -t .

# Go port (see GO.md). Same notes, same env vars.
go-build:        ## build build/fitcheck
	go build -o build/fitcheck ./cmd/fitcheck

go-test:         ## Go unit tests (offline, sample notes)
	ANTHROPIC_API_KEY= go test ./...

go-eval: go-build ## retrieval evals with the Go agent
	./build/fitcheck eval

go-serve: go-build ## run the Go candidate agent (A2A) on :8787
	./build/fitcheck serve

go-api: go-build ## run the REST API server on :8080
	./build/fitcheck api

go-match-bench: go-build ## run candidate-job matching benchmark (25 pairs)
	./build/fitcheck match-bench

go-interview: go-build ## scripted panel interviews both jobs over A2A
	./build/fitcheck interview both
