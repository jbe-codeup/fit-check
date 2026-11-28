package api

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/jbe-codeup/fit-check/internal/answer"
	"github.com/jbe-codeup/fit-check/internal/config"
)

func newTestAPI(t *testing.T) *Server {
	t.Helper()
	notes, _ := filepath.Abs("../../sample_notes")
	cfg := config.Config{
		NotesDir:  notes,
		Index:     filepath.Join(t.TempDir(), "index.json"),
		Threshold: 0.10,
		TopK:      5,
	}
	cand := config.LoadCandidate(notes)
	agent, err := answer.New(cfg, cand, nil)
	if err != nil {
		t.Fatalf("failed to create agent: %v", err)
	}
	return New(agent, cfg)
}

func TestHealthEndpoint(t *testing.T) {
	srv := newTestAPI(t)
	req := httptest.NewRequest(http.MethodGet, "/api/health", nil)
	w := httptest.NewRecorder()

	srv.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	var res map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if res["status"] != "ok" {
		t.Errorf("expected status 'ok', got %v", res["status"])
	}
}

func TestCandidateEndpoint(t *testing.T) {
	srv := newTestAPI(t)
	req := httptest.NewRequest(http.MethodGet, "/api/candidate", nil)
	w := httptest.NewRecorder()

	srv.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	var res map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if res["name"] == "" {
		t.Errorf("expected candidate name, got empty")
	}
}

func TestAskEndpoint(t *testing.T) {
	srv := newTestAPI(t)

	// Valid question
	body := bytes.NewReader([]byte(`{"question": "Has the candidate mentored junior engineers?"}`))
	req := httptest.NewRequest(http.MethodPost, "/api/ask", body)
	w := httptest.NewRecorder()

	srv.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d: %s", w.Code, w.Body.String())
	}

	var res answer.Result
	if err := json.Unmarshal(w.Body.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if res.Status != answer.Answered {
		t.Errorf("expected status 'answered', got %q", res.Status)
	}
	if len(res.Citations) == 0 {
		t.Errorf("expected citations for answered question")
	}

	// Missing / empty question
	badBody := bytes.NewReader([]byte(`{"question": ""}`))
	badReq := httptest.NewRequest(http.MethodPost, "/api/ask", badBody)
	badW := httptest.NewRecorder()
	srv.ServeHTTP(badW, badReq)
	if badW.Code != http.StatusBadRequest {
		t.Errorf("expected status 400 for empty question, got %d", badW.Code)
	}
}

func TestSearchAndNotesEndpoints(t *testing.T) {
	srv := newTestAPI(t)

	// Search
	req := httptest.NewRequest(http.MethodGet, "/api/search?q=lambda", nil)
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("search: expected status 200, got %d", w.Code)
	}

	// Notes
	reqNotes := httptest.NewRequest(http.MethodGet, "/api/notes", nil)
	wNotes := httptest.NewRecorder()
	srv.ServeHTTP(wNotes, reqNotes)
	if wNotes.Code != http.StatusOK {
		t.Fatalf("notes: expected status 200, got %d", wNotes.Code)
	}
}
