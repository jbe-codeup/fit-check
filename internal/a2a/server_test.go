package a2a

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/jbe-codeup/fit-check/internal/answer"
	"github.com/jbe-codeup/fit-check/internal/config"
)

func newTestServer(t *testing.T, token string, perMinute int) *Server {
	t.Helper()
	notes, _ := filepath.Abs("../../sample_notes")
	cfg := config.Config{NotesDir: notes, Index: filepath.Join(t.TempDir(), "index.json"), Threshold: 0.10, TopK: 5}
	a, err := answer.New(cfg, config.LoadCandidate(notes), nil)
	if err != nil {
		t.Fatal(err)
	}
	return NewServer(a, token, perMinute, "")
}

func send(t *testing.T, s *Server, text string, data map[string]any) Response {
	t.Helper()
	parts := []Part{TextPart(text)}
	if data != nil {
		parts = append(parts, DataPart(data))
	}
	params, _ := json.Marshal(SendParams{Message: Message{Role: "user", MessageID: "m1", Parts: parts}})
	return s.HandleRPC(context.Background(), Request{JSONRPC: "2.0", ID: 1, Method: "message/send", Params: params}, "test")
}

func TestAnswerOverRPC(t *testing.T) {
	r := send(t, newTestServer(t, "", 30), "Has the candidate mentored junior engineers?", nil)
	if r.Error != nil || r.Result == nil {
		t.Fatalf("got %+v", r)
	}
	if st := r.Result.Data()["status"]; st != answer.Answered {
		t.Fatalf("status = %v", st)
	}
}

func TestTwoWayIntents(t *testing.T) {
	s := newTestServer(t, "", 30)
	if r := send(t, s, "Any questions?", map[string]any{"intent": "ask_role"}); r.Result.Text() != "Is this role funded and actively hiring?" {
		t.Fatalf("ask_role = %q", r.Result.Text())
	}
	if r := send(t, s, "Yes, it's funded.", map[string]any{"intent": "role_answer"}); r.Result.Data()["status"] != "noted" {
		t.Fatalf("role_answer = %+v", r.Result.Data())
	}
}

func TestRPCErrors(t *testing.T) {
	s := newTestServer(t, "", 30)
	if r := s.HandleRPC(context.Background(), Request{JSONRPC: "2.0", ID: 1, Method: "tasks/get"}, "x"); r.Error == nil || r.Error.Code != -32601 {
		t.Fatalf("unknown method: %+v", r)
	}
	if r := send(t, s, "", nil); r.Error == nil || r.Error.Code != -32602 {
		t.Fatalf("empty text: %+v", r)
	}
}

func TestHTTPGuardsAndClient(t *testing.T) {
	s := newTestServer(t, "secret", 2)
	ts := httptest.NewServer(s)
	defer ts.Close()
	ctx := context.Background()

	card, err := NewClient(ts.URL, "").Card(ctx)
	if err != nil || card["security"] == nil {
		t.Fatalf("card = %v, %v", card, err)
	}
	if _, err := NewClient(ts.URL, "wrong").Send(ctx, "hi", nil, ""); err == nil {
		t.Fatal("bad token should fail")
	}
	c := NewClient(ts.URL, "secret")
	if _, err := c.Send(ctx, "Where did they study?", nil, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Send(ctx, "Where did they study?", nil, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Send(ctx, "Where did they study?", nil, ""); err == nil {
		t.Fatal("third call in a minute should be rate limited")
	}
}

func TestHandleLambda(t *testing.T) {
	s := newTestServer(t, "", 30)
	ctx := context.Background()

	// 1. GET agent card via Lambda payload format 2.0
	event := map[string]any{
		"rawPath": "/.well-known/agent-card.json",
		"requestContext": map[string]any{
			"http": map[string]any{
				"method":   "GET",
				"sourceIp": "127.0.0.1",
			},
			"domainName": "agent.example.com",
		},
	}
	res, err := s.HandleLambda(ctx, event)
	if err != nil {
		t.Fatalf("HandleLambda error: %v", err)
	}
	if code := res["statusCode"]; code != 200 {
		t.Fatalf("expected status 200, got %v", code)
	}

	// 2. POST message/send via Lambda
	params, _ := json.Marshal(SendParams{Message: Message{Role: "user", MessageID: "m1", Parts: []Part{TextPart("Has the candidate mentored junior engineers?")}}})
	reqBody, _ := json.Marshal(Request{JSONRPC: "2.0", ID: "req-1", Method: "message/send", Params: params})

	postEvent := map[string]any{
		"rawPath": "/",
		"requestContext": map[string]any{
			"http": map[string]any{
				"method":   "POST",
				"sourceIp": "127.0.0.1",
			},
			"domainName": "agent.example.com",
		},
		"body": string(reqBody),
	}
	postRes, err := s.HandleLambda(ctx, postEvent)
	if err != nil {
		t.Fatalf("HandleLambda error: %v", err)
	}
	if code := postRes["statusCode"]; code != 200 {
		t.Fatalf("expected status 200, got %v", code)
	}
}
