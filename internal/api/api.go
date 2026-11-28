// Package api provides a standard REST HTTP API scaffold for fit-check.
// Designed for easy extension during development and live testing.
package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/jbe-codeup/fit-check/internal/answer"
	"github.com/jbe-codeup/fit-check/internal/config"
	"github.com/jbe-codeup/fit-check/internal/matching"
	"github.com/jbe-codeup/fit-check/internal/panel"
	"github.com/jbe-codeup/fit-check/internal/retrieval"
)

// Server is the HTTP REST API server wrapping the candidate agent.
type Server struct {
	Agent   *answer.Agent
	Config  config.Config
	Matcher matching.Matcher
	mux     *http.ServeMux
}

// New constructs and registers routes for a new REST API Server.
func New(agent *answer.Agent, cfg config.Config) *Server {
	s := &Server{
		Agent:   agent,
		Config:  cfg,
		Matcher: matching.NewBaselineMatcher(),
		mux:     http.NewServeMux(),
	}
	s.registerRoutes()
	return s
}

// registerRoutes wires all endpoints to the router.
func (s *Server) registerRoutes() {
	// Base & Health
	s.mux.HandleFunc("GET /health", s.handleHealth)
	s.mux.HandleFunc("GET /api/health", s.handleHealth)

	// Candidate Profile & Notes
	s.mux.HandleFunc("GET /api/candidate", s.handleCandidate)
	s.mux.HandleFunc("GET /api/search", s.handleSearch)
	s.mux.HandleFunc("GET /api/notes", s.handleNotes)

	// Career Q&A
	s.mux.HandleFunc("POST /api/ask", s.handleAsk)

	// Candidate-Job Matching & Benchmark
	s.mux.HandleFunc("POST /api/match", s.handleMatch)
	s.mux.HandleFunc("GET /api/benchmark", s.handleBenchmark)

	// =========================================================================
	// Add your new custom API endpoints here:
	// =========================================================================
	// Example:
	// s.mux.HandleFunc("GET /api/v1/ping", s.handlePing)
}

// ServeHTTP implements http.Handler with standard CORS and JSON headers.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	// Enable CORS for easy curl, frontend, or browser console testing
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")

	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusNoContent)
		return
	}

	s.mux.ServeHTTP(w, r)
}

// -----------------------------------------------------------------------------
// Endpoint Handlers
// -----------------------------------------------------------------------------

// handleHealth returns basic health status and uptime information.
func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":    "ok",
		"candidate": s.Agent.Candidate.Name,
		"timestamp": time.Now().UTC().Format(time.RFC3339),
	})
}

// handleCandidate returns the loaded candidate profile.
func (s *Server) handleCandidate(w http.ResponseWriter, r *http.Request) {
	c := s.Agent.Candidate
	writeJSON(w, http.StatusOK, map[string]any{
		"name":               c.Name,
		"first":              c.First,
		"role":               c.Role,
		"contact":            c.Contact,
		"pronouns":           map[string]string{"subject": c.Subj, "object": c.Obj, "possessive": c.Pos},
		"questions_for_role": c.QuestionsForRole,
		"fictional":          c.Fictional,
	})
}

// AskRequest represents the payload for POST /api/ask.
type AskRequest struct {
	Question string `json:"question"`
}

// handleAsk answers a career question using the candidate notes index.
func (s *Server) handleAsk(w http.ResponseWriter, r *http.Request) {
	var req AskRequest
	if err := readJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body: "+err.Error())
		return
	}

	q := strings.TrimSpace(req.Question)
	if q == "" {
		writeError(w, http.StatusBadRequest, "field 'question' is required")
		return
	}

	res := s.Agent.Ask(r.Context(), q)
	writeJSON(w, http.StatusOK, res)
}

// handleSearch performs a direct semantic / TF-IDF search on the notes index.
func (s *Server) handleSearch(w http.ResponseWriter, r *http.Request) {
	query := strings.TrimSpace(r.URL.Query().Get("q"))
	if query == "" {
		writeError(w, http.StatusBadRequest, "query parameter 'q' is required")
		return
	}

	ret := s.Agent.Retriever
	if ret == nil {
		writeError(w, http.StatusInternalServerError, "retriever not initialized")
		return
	}

	hits := ret.Search(query, s.Config.TopK)
	writeJSON(w, http.StatusOK, map[string]any{
		"query": query,
		"count": len(hits),
		"hits":  hits,
	})
}

// handleNotes returns all indexed chunks from the notes directory.
func (s *Server) handleNotes(w http.ResponseWriter, r *http.Request) {
	ret := s.Agent.Retriever
	if ret == nil {
		writeError(w, http.StatusInternalServerError, "retriever not initialized")
		return
	}

	chunks := ret.Chunks
	summary := make([]map[string]any, len(chunks))
	for i, c := range chunks {
		summary[i] = map[string]any{
			"id":      c.ID,
			"note":    c.Note,
			"heading": c.Heading,
			"chars":   len(c.Text),
		}
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"total_chunks": len(chunks),
		"chunks":       summary,
	})
}

// handleMatch evaluates candidate fit against a provided job.
func (s *Server) handleMatch(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Job matching.Job `json:"job"`
	}
	if err := readJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body: "+err.Error())
		return
	}

	// Prepare candidate profile from loaded agent notes
	var fullText strings.Builder
	var chunks []retrieval.Chunk
	if s.Agent.Retriever != nil {
		chunks = s.Agent.Retriever.Chunks
		for _, c := range chunks {
			fullText.WriteString(c.Text)
			fullText.WriteString("\n\n")
		}
	}

	cand := matching.Candidate{
		ID:       s.Agent.Candidate.Name,
		Name:     s.Agent.Candidate.Name,
		Role:     s.Agent.Candidate.Role,
		NotesDir: s.Config.NotesDir,
		Chunks:   chunks,
		FullText: fullText.String(),
	}

	result := s.Matcher.Match(cand, req.Job)
	writeJSON(w, http.StatusOK, result)
}

// handleBenchmark runs the evaluation benchmark over the 25 ground-truth pairs.
func (s *Server) handleBenchmark(w http.ResponseWriter, r *http.Request) {
	bench, err := matching.LoadBenchmark(s.Config.Root)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "failed to load benchmark: "+err.Error())
		return
	}

	report := bench.Run(s.Matcher)
	writeJSON(w, http.StatusOK, report)
}

// -----------------------------------------------------------------------------
// JSON Serialization Helpers
// -----------------------------------------------------------------------------

// writeJSON writes data as JSON with the given HTTP status code.
func writeJSON(w http.ResponseWriter, status int, data any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(data)
}

// writeError writes a structured JSON error response.
func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]any{
		"error":  message,
		"status": status,
	})
}

// readJSON decodes a JSON request body with a size limit (1 MB).
func readJSON(r *http.Request, dst any) error {
	if r.Body == nil {
		return errors.New("empty request body")
	}
	defer r.Body.Close()

	dec := json.NewDecoder(io.LimitReader(r.Body, 1<<20))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("decode json: %w", err)
	}
	return nil
}

// Ensure unused import check for panel is satisfied.
var _ = panel.Panel
