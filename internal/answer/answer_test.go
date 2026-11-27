package answer

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jbe-codeup/fit-check/internal/config"
	"github.com/jbe-codeup/fit-check/internal/llm"
)

type fakeLLM struct {
	text string
	err  error
}

func (f fakeLLM) JSON(context.Context, llm.Request) (llm.Response, error) {
	return llm.Response{Text: f.text, StopReason: "end_turn"}, f.err
}

func newTestAgent(t *testing.T, client llm.Client) *Agent {
	t.Helper()
	notes, _ := filepath.Abs("../../sample_notes")
	cfg := config.Config{NotesDir: notes, Index: filepath.Join(t.TempDir(), "index.json"), Model: "test-model", Threshold: 0.10, TopK: 5}
	a, err := New(cfg, config.LoadCandidate(notes), client)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func TestRulesNeverCallTheModel(t *testing.T) {
	a := newTestAgent(t, fakeLLM{err: errors.New("must not be called")})
	cases := map[string]string{
		"What salary is the candidate looking for?":   Personal,
		"Do they know Salesforce Apex?":               IDK,
		"Have they shipped native iOS apps in Swift?": IDK,
	}
	for q, want := range cases {
		if r := a.Ask(context.Background(), q); r.Status != want {
			t.Errorf("%q: status %s, want %s", q, r.Status, want)
		}
	}
	if r := a.Ask(context.Background(), "Does the candidate have Kubernetes experience?"); len(r.NearestCitations) == 0 {
		t.Errorf("Kubernetes gap should cite the nearest real experience: %+v", r)
	}
}

func TestExtractiveQuotesWithCitations(t *testing.T) {
	r := newTestAgent(t, nil).Ask(context.Background(), "How did they improve deploy reliability?")
	if r.Status != Answered || r.Mode != "extractive" || len(r.Citations) == 0 {
		t.Fatalf("got %+v", r)
	}
	if !strings.HasPrefix(r.Answer, "Alex's notes say:") {
		t.Fatalf("answer = %q", r.Answer)
	}
}

func TestGenerateDropsUncitedAnswers(t *testing.T) {
	q := "How did they improve deploy reliability?"
	a := newTestAgent(t, nil)
	hits, _ := a.Retrieve(q)

	a.LLM = fakeLLM{text: `{"can_answer": true, "answer": "Made up.", "cited_chunks": ["not-a-chunk"]}`}
	if r := a.Ask(context.Background(), q); r.Status != IDK {
		t.Fatalf("uncited answer should become idk, got %s", r.Status)
	}
	a.LLM = fakeLLM{text: `{"can_answer": true, "answer": "Alex fixed it.", "cited_chunks": ["` + hits[0].ID + `"]}`}
	if r := a.Ask(context.Background(), q); r.Status != Answered || r.Mode != "claude" || r.Citations[0].ChunkID != hits[0].ID {
		t.Fatalf("got %+v", r)
	}
	a.LLM = fakeLLM{err: &llm.APIError{Status: 429, Type: "rate_limit_error"}}
	if r := a.Ask(context.Background(), q); r.Status != AtLimit {
		t.Fatalf("429 should be at_limit, got %s", r.Status)
	}
}
