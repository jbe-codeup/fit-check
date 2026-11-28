package a2a

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/base64"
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

	"github.com/jbe-codeup/fit-check/internal/answer"
)

const (
	// Version of the candidate A2A server implementation.
	Version = "0.1.0"

	// MaxBody is the maximum permitted JSON-RPC payload in bytes (16 KB).
	MaxBody = 16_000
)

// Server serves a candidate agent over the A2A protocol (JSON-RPC transport).
//
// Guards and configuration:
//   - Token: Bearer token required in "Authorization: Bearer <token>" (FITCHECK_A2A_TOKEN)
//   - RateLimit: Sliding 1-minute window rate limit per client (FITCHECK_RATE_LIMIT, default 30)
//   - LogPath: Path to JSON-lines audit log for incoming inquiries (FITCHECK_LOG)
type Server struct {
	Agent   *answer.Agent
	Token   string
	LogPath string
	limiter *rateLimiter
	logMu   sync.Mutex
}

// NewServer initializes an A2A Server wrapping a candidate agent with security guards.
func NewServer(agent *answer.Agent, token string, perMinute int, logPath string) *Server {
	if perMinute <= 0 {
		perMinute = 30
	}
	return &Server{
		Agent:   agent,
		Token:   token,
		LogPath: logPath,
		limiter: newRateLimiter(perMinute),
	}
}

// Card produces the agent card metadata conforming to A2A protocolVersion 0.3.0.
func (s *Server) Card(baseURL string) map[string]any {
	c := s.Agent.Candidate
	role := ""
	if c.Role != "" {
		role = ", " + c.Role
	}

	description := fmt.Sprintf(
		"AI representative of %s%s. Answers recruiter questions only from %s own career notes, "+
			"cites the note it used, and says \"I don't know\" when the notes don't cover something.",
		c.Name, role, c.Pos,
	)
	if c.Fictional {
		description += " This is a fictional sample candidate."
	}

	card := map[string]any{
		"protocolVersion":    "0.3.0",
		"name":               fmt.Sprintf("%s (candidate agent)", c.Name),
		"description":        description,
		"url":                strings.TrimRight(baseURL, "/") + "/",
		"preferredTransport": "JSONRPC",
		"version":            Version,
		"capabilities":       map[string]any{"streaming": false, "pushNotifications": false},
		"defaultInputModes":  []string{"text/plain"},
		"defaultOutputModes": []string{"text/plain", "application/json"},
		"skills": []map[string]any{
			{
				"id":          "career-qa",
				"name":        "Career questions",
				"description": fmt.Sprintf("Experience, projects and skills, answered with citations to %s's notes.", c.First),
				"tags":        []string{"recruiting", "career", "backend", "citations"},
				"examples": []string{
					fmt.Sprintf("What has %s built with Go and AWS?", c.First),
					fmt.Sprintf("Tell me about a production reliability problem %s fixed.", c.Subj),
					fmt.Sprintf("Has %s mentored other engineers?", c.First),
				},
			},
		},
	}

	if s.Token != "" {
		card["securitySchemes"] = map[string]any{
			"bearer": map[string]any{
				"type":   "http",
				"scheme": "bearer",
			},
		}
		card["security"] = []map[string]any{
			{"bearer": []string{}},
		}
	}

	return card
}

// HandleRPC processes a single JSON-RPC 2.0 request and returns the response.
// Decoupled from HTTP so it can be called directly by unit tests or serverless handlers.
func (s *Server) HandleRPC(ctx context.Context, req Request, caller string) Response {
	if req.JSONRPC != "2.0" || req.Method == "" {
		return rpcError(req.ID, CodeInvalidRequest, "Invalid Request")
	}
	if req.Method != MethodMessageSend {
		return rpcError(req.ID, CodeMethodNotFound, fmt.Sprintf("Method not found: %s", req.Method))
	}

	var params SendParams
	if len(req.Params) > 0 {
		_ = json.Unmarshal(req.Params, &params)
	}

	msg := params.Message
	question := strings.TrimSpace(msg.Text())
	if question == "" {
		return rpcError(req.ID, CodeInvalidParams, "params.message needs a text part")
	}

	disclosure := s.Agent.Disclosure()
	dataPayload := msg.Data()
	intent, _ := dataPayload["intent"].(string)

	switch intent {
	case IntentAskRole:
		// Candidate turn to ask a question back (defined in candidate.json)
		s.log(map[string]any{"caller": caller, "intent": intent})
		roleQuestion := ""
		if len(s.Agent.Candidate.QuestionsForRole) > 0 {
			roleQuestion = s.Agent.Candidate.QuestionsForRole[0]
		}
		return reply(req.ID, msg, roleQuestion, map[string]any{
			"status":     "question",
			"citations":  []any{},
			"disclosure": disclosure,
			"mode":       "rule",
		})

	case IntentRoleAnswer:
		// Recruiter provided an answer to the candidate's inquiry
		s.log(map[string]any{
			"caller": caller,
			"intent": intent,
			"q":      clip(question, 500),
		})
		text := fmt.Sprintf("Thanks, I'll pass that on to %s.", s.Agent.Candidate.First)
		return reply(req.ID, msg, text, map[string]any{
			"status":     "noted",
			"citations":  []any{},
			"disclosure": disclosure,
			"mode":       "rule",
		})
	}

	// Default: answer question from career notes with citations
	started := time.Now()
	res := s.Agent.Ask(ctx, question)
	s.log(map[string]any{
		"caller": caller,
		"q":      clip(question, 500),
		"status": res.Status,
		"ms":     time.Since(started).Milliseconds(),
	})

	data := map[string]any{
		"status":     res.Status,
		"citations":  res.Citations,
		"disclosure": res.Disclosure,
		"mode":       res.Mode,
		"model":      nilIfEmpty(res.Model),
	}
	if len(res.NearestCitations) > 0 {
		data["nearest_citations"] = res.NearestCitations
	}

	return reply(req.ID, msg, res.Answer, data)
}

// reply crafts a standard A2A message response.
func reply(id any, in Message, text string, data map[string]any) Response {
	ctxID := in.ContextID
	if ctxID == "" {
		ctxID = newUUID()
	}

	return Response{
		JSONRPC: "2.0",
		ID:      id,
		Result: &Message{
			Kind:      "message",
			Role:      RoleAgent,
			MessageID: newUUID(),
			ContextID: ctxID,
			Parts: []Part{
				TextPart(text),
				DataPart(data),
			},
		},
	}
}

// ServeHTTP handles HTTP requests for agent card discovery, health, and JSON-RPC dispatch.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	code, payload := s.dispatch(
		r.Context(),
		r.Method,
		r.URL.Path,
		r.Header.Get("Authorization"),
		clientIP(r),
		baseURL(r),
		r.Body,
	)

	bodyBytes, _ := json.Marshal(payload)
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Length", fmt.Sprintf("%d", len(bodyBytes)))
	w.WriteHeader(code)
	_, _ = w.Write(bodyBytes)
}

// dispatch routes requests and applies security, rate limit, and payload size checks.
func (s *Server) dispatch(
	ctx context.Context,
	method string,
	path string,
	authHeader string,
	caller string,
	baseURL string,
	bodyReader io.Reader,
) (int, any) {
	// 1. GET discovery routes
	if method == http.MethodGet {
		switch path {
		case "/.well-known/agent-card.json", "/.well-known/agent.json":
			return http.StatusOK, s.Card(baseURL)
		case "/", "/health":
			return http.StatusOK, map[string]any{
				"ok":    true,
				"agent": s.Agent.Candidate.Name,
				"card":  "/.well-known/agent-card.json",
			}
		}
	}

	// 2. Reject non-POST or unfamiliar paths
	if method != http.MethodPost || (path != "/" && path != "/a2a") {
		return http.StatusNotFound, map[string]string{"error": "not found"}
	}

	// 3. Authorization check
	if !s.isAuthorized(authHeader) {
		return http.StatusUnauthorized, rpcError(nil, CodeUnauthorized, "Unauthorized")
	}

	// 4. Rate limiting check
	if !s.limiter.allow(caller) {
		return http.StatusTooManyRequests, rpcError(nil, CodeRateLimited, "Too many requests, try again in a minute")
	}

	// 5. Read body with size ceiling
	if bodyReader == nil {
		bodyReader = strings.NewReader("{}")
	}
	body, err := io.ReadAll(io.LimitReader(bodyReader, MaxBody+1))
	if err != nil {
		return http.StatusBadRequest, rpcError(nil, CodeParseError, "Parse error")
	}
	if len(body) > MaxBody {
		return http.StatusRequestEntityTooLarge, rpcError(nil, CodeInvalidRequest, "Request too large")
	}
	if len(body) == 0 {
		body = []byte("{}")
	}

	// 6. Parse JSON-RPC envelope
	var req Request
	if err := json.Unmarshal(body, &req); err != nil {
		return http.StatusBadRequest, rpcError(nil, CodeParseError, "Parse error")
	}

	return http.StatusOK, s.HandleRPC(ctx, req, caller)
}

// HandleLambda adapts AWS Lambda / API Gateway payload format 2.0 events.
func (s *Server) HandleLambda(ctx context.Context, event map[string]any) (map[string]any, error) {
	httpCtx, _ := event["requestContext"].(map[string]any)["http"].(map[string]any)

	method, _ := httpCtx["method"].(string)
	if method == "" {
		method, _ = event["httpMethod"].(string)
	}
	if method == "" {
		method = http.MethodGet
	}

	path, _ := event["rawPath"].(string)
	if path == "" {
		path, _ = event["path"].(string)
	}
	if path == "" {
		path = "/"
	}

	headers := make(map[string]string)
	if rawHeaders, ok := event["headers"].(map[string]any); ok {
		for k, v := range rawHeaders {
			if vs, ok := v.(string); ok {
				headers[strings.ToLower(k)] = vs
			}
		}
	}

	var bodyBytes []byte
	rawBody, _ := event["body"].(string)
	isB64, _ := event["isBase64Encoded"].(bool)
	if isB64 {
		bodyBytes, _ = base64.StdEncoding.DecodeString(rawBody)
	} else {
		bodyBytes = []byte(rawBody)
	}

	caller, _ := httpCtx["sourceIp"].(string)
	if caller == "" {
		caller = "unknown"
	}

	host := headers["host"]
	if host == "" {
		host, _ = event["requestContext"].(map[string]any)["domainName"].(string)
	}
	if host == "" {
		host = "localhost"
	}

	code, payload := s.dispatch(
		ctx,
		method,
		path,
		headers["authorization"],
		caller,
		"https://"+host,
		strings.NewReader(string(bodyBytes)),
	)

	jsonBytes, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}

	return map[string]any{
		"statusCode": code,
		"headers":    map[string]string{"content-type": "application/json"},
		"body":       string(jsonBytes),
	}, nil
}

// isAuthorized validates the Bearer token using constant-time comparison.
func (s *Server) isAuthorized(authHeader string) bool {
	if s.Token == "" {
		return true
	}
	expected := "Bearer " + s.Token
	return subtle.ConstantTimeCompare([]byte(authHeader), []byte(expected)) == 1
}

// log writes an audit entry in JSON-lines format.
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

	_, _ = f.Write(append(b, '\n'))
}

// rateLimiter implements a sliding 1-minute window rate limiter with auto-eviction of expired keys.
type rateLimiter struct {
	perMinute int
	mu        sync.Mutex
	hits      map[string][]time.Time
}

func newRateLimiter(perMinute int) *rateLimiter {
	return &rateLimiter{
		perMinute: perMinute,
		hits:      make(map[string][]time.Time),
	}
}

func (l *rateLimiter) allow(key string) bool {
	now := time.Now()
	cutoff := now.Add(-time.Minute)

	l.mu.Lock()
	defer l.mu.Unlock()

	q := l.hits[key]
	// Evict entries older than 1 minute
	validStart := 0
	for validStart < len(q) && q[validStart].Before(cutoff) {
		validStart++
	}
	q = q[validStart:]

	if len(q) == 0 {
		delete(l.hits, key)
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
	if r.TLS != nil || r.Header.Get("X-Forwarded-Proto") == "https" {
		scheme = "https"
	}
	return scheme + "://" + r.Host
}

func clientIP(r *http.Request) string {
	if xff := r.Header.Get("X-Forwarded-For"); xff != "" {
		parts := strings.Split(xff, ",")
		if ip := strings.TrimSpace(parts[0]); ip != "" {
			return ip
		}
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return host
}

func newUUID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = (b[6] & 0x0f) | 0x40 // Version 4
	b[8] = (b[8] & 0x3f) | 0x80 // RFC 4122 variant
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:])
}

func clip(s string, n int) string {
	runes := []rune(s)
	if len(runes) > n {
		return string(runes[:n])
	}
	return s
}

func nilIfEmpty(s string) any {
	if s == "" {
		return nil
	}
	return s
}
