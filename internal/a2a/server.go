package a2a

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"crypto/rand"

	"github.com/jbe-codeup/fit-check/internal/answer"
)

const (
	Version = "0.1.0"
	MaxBody = 16_000
)

// Server serves one candidate agent over A2A.
//
// Guards, all optional:
//
//	Token      if set, callers must send "Authorization: Bearer <token>" (FITCHECK_A2A_TOKEN)
//	RateLimit  requests per minute per caller (FITCHECK_RATE_LIMIT, default 30)
//	LogPath    JSON-lines log of questions and statuses (FITCHECK_LOG, default build/questions.log)
type Server struct {
	Agent   *answer.Agent
	Token   string
	LogPath string
	limiter *rateLimiter
	logMu   sync.Mutex
}

// NewServer wires an agent with guards.
func NewServer(agent *answer.Agent, token string, perMinute int, logPath string) *Server {
	return &Server{Agent: agent, Token: token, LogPath: logPath, limiter: newRateLimiter(perMinute)}
}

// Card is the agent card other agents discover.
func (s *Server) Card(baseURL string) map[string]any {
	c := s.Agent.Candidate
	role := ""
	if c.Role != "" {
		role = ", " + c.Role
	}
	desc := fmt.Sprintf("AI representative of %s%s. Answers recruiter questions only from %s own career notes, "+
		"cites the note it used, and says \"I don't know\" when the notes don't cover something.", c.Name, role, c.Pos)
	if c.Fictional {
		desc += " This is a fictional sample candidate."
	}
	card := map[string]any{
		"protocolVersion":    "0.3.0",
		"name":               c.Name + " (candidate agent)",
		"description":        desc,
		"url":                strings.TrimRight(baseURL, "/") + "/",
		"preferredTransport": "JSONRPC",
		"version":            Version,
		"capabilities":       map[string]any{"streaming": false, "pushNotifications": false},
		"defaultInputModes":  []string{"text/plain"},
		"defaultOutputModes": []string{"text/plain", "application/json"},
		"skills": []map[string]any{{
			"id":          "career-qa",
			"name":        "Career questions",
			"description": fmt.Sprintf("Experience, projects and skills, answered with citations to %s's notes.", c.First),
			"tags":        []string{"recruiting", "career", "backend", "citations"},
			"examples": []string{
				fmt.Sprintf("What has %s built with Go and AWS?", c.First),
				fmt.Sprintf("Tell me about a production reliability problem %s fixed.", c.Subj),
				fmt.Sprintf("Has %s mentored other engineers?", c.First),
			},
		}},
	}
	if s.Token != "" {
		card["securitySchemes"] = map[string]any{"bearer": map[string]any{"type": "http", "scheme": "bearer"}}
		card["security"] = []map[string]any{{"bearer": []string{}}}
	}
	return card
}

// HandleRPC is one JSON-RPC request in, one response out. No HTTP, so tests and
// a serverless handler can call it directly.
func (s *Server) HandleRPC(ctx context.Context, req Request, caller string) Response {
	if req.JSONRPC != "2.0" || req.Method == "" {
		return rpcError(req.ID, -32600, "Invalid Request")
	}
	if req.Method != "message/send" {
		return rpcError(req.ID, -32601, "Method not found: "+req.Method)
	}
	var p SendParams
	if len(req.Params) > 0 {
		_ = json.Unmarshal(req.Params, &p)
	}
	msg := p.Message
	question := strings.TrimSpace(msg.Text())
	if question == "" {
		return rpcError(req.ID, -32602, "params.message needs a text part")
	}

	disclosure := s.Agent.Disclosure()
	switch intent, _ := msg.Data()["intent"].(string); intent {
	case "ask_role":
		// Two-way: the candidate side gets to ask one question too (set in candidate.json).
		s.log(map[string]any{"caller": caller, "intent": intent})
		return reply(req.ID, msg, s.Agent.Candidate.QuestionsForRole[0],
			map[string]any{"status": "question", "citations": []any{}, "disclosure": disclosure, "mode": "rule"})
	case "role_answer":
		s.log(map[string]any{"caller": caller, "intent": intent, "q": clip(question, 500)})
		return reply(req.ID, msg, fmt.Sprintf("Thanks, I'll pass that on to %s.", s.Agent.Candidate.First),
			map[string]any{"status": "noted", "citations": []any{}, "disclosure": disclosure, "mode": "rule"})
	}

	started := time.Now()
	r := s.Agent.Ask(ctx, question)
	s.log(map[string]any{"caller": caller, "q": clip(question, 500), "status": r.Status, "ms": time.Since(started).Milliseconds()})

	data := map[string]any{
		"status":     r.Status,
		"citations":  r.Citations,
		"disclosure": r.Disclosure,
		"mode":       r.Mode,
		"model":      nilIfEmpty(r.Model),
	}
	if len(r.NearestCitations) > 0 {
		data["nearest_citations"] = r.NearestCitations // a gap, with the closest real experience
	}
	return reply(req.ID, msg, r.Answer, data)
}

func reply(id any, in Message, text string, data map[string]any) Response {
	ctxID := in.ContextID
	if ctxID == "" {
		ctxID = newID()
	}
	return Response{JSONRPC: "2.0", ID: id, Result: &Message{
		Kind: "message", Role: "agent", MessageID: newID(), ContextID: ctxID,
		Parts: []Part{TextPart(text), DataPart(data)},
	}}
}

// ServeHTTP routes the card, health check and JSON-RPC endpoint.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	code, payload := s.dispatch(r)
	b, _ := json.Marshal(payload)
	w.Header().Set("content-type", "application/json")
	w.WriteHeader(code)
	w.Write(b)
}

func (s *Server) dispatch(r *http.Request) (int, any) {
	path := r.URL.Path
	if r.Method == http.MethodGet {
		switch path {
		case "/.well-known/agent-card.json", "/.well-known/agent.json":
			return 200, s.Card(baseURL(r))
		case "/", "/health":
			return 200, map[string]any{"ok": true, "agent": s.Agent.Candidate.Name, "card": "/.well-known/agent-card.json"}
		}
	}
	if r.Method != http.MethodPost || (path != "/" && path != "/a2a") {
		return 404, map[string]string{"error": "not found"}
	}
	if s.Token != "" && r.Header.Get("Authorization") != "Bearer "+s.Token {
		return 401, rpcError(nil, -32001, "Unauthorized")
	}
	caller := clientIP(r)
	if !s.limiter.allow(caller) {
		return 429, rpcError(nil, -32002, "Too many requests, try again in a minute")
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, MaxBody+1))
	if err != nil {
		return 400, rpcError(nil, -32700, "Parse error")
	}
	if len(body) > MaxBody {
		return 413, rpcError(nil, -32600, "Request too large")
	}
	if len(body) == 0 {
		body = []byte("{}")
	}
	var req Request
	if err := json.Unmarshal(body, &req); err != nil {
		return 400, rpcError(nil, -32700, "Parse error")
	}
	return 200, s.HandleRPC(r.Context(), req, caller)
}

func (s *Server) log(entry map[string]any) {
	if s.LogPath == "" {
		return
	}
	entry["t"] = time.Now().Unix()
	b, err := json.Marshal(entry)
	if err != nil {
		return
	}
	s.logMu.Lock()
	defer s.logMu.Unlock()
	if err := os.MkdirAll(filepath.Dir(s.LogPath), 0o755); err != nil {
		return
	}
	f, err := os.OpenFile(s.LogPath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	f.Write(append(b, '\n'))
}

// rateLimiter is a sliding one-minute window per caller.
type rateLimiter struct {
	perMinute int
	mu        sync.Mutex
	hits      map[string][]time.Time
}

func newRateLimiter(perMinute int) *rateLimiter {
	return &rateLimiter{perMinute: perMinute, hits: map[string][]time.Time{}}
}

func (l *rateLimiter) allow(key string) bool {
	now := time.Now()
	l.mu.Lock()
	defer l.mu.Unlock()
	q := l.hits[key]
	for len(q) > 0 && now.Sub(q[0]) > time.Minute {
		q = q[1:]
	}
	if len(q) >= l.perMinute {
		l.hits[key] = q
		return false
	}
	l.hits[key] = append(q, now)
	return true
}

func baseURL(r *http.Request) string {
	scheme := "http"
	if r.TLS != nil {
		scheme = "https"
	}
	return scheme + "://" + r.Host
}

func clientIP(r *http.Request) string {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return host
}

func newID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = b[6]&0x0f | 0x40
	b[8] = b[8]&0x3f | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:])
}

func clip(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n])
	}
	return s
}

func nilIfEmpty(s string) any {
	if s == "" {
		return nil
	}
	return s
}
