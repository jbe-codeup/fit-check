// Package llm is a minimal Claude Messages API client (net/http, no SDK) for
// structured-output calls, plus readable, key-redacted error logs.
//
// Every Claude call in fitcheck asks for JSON matching a schema via
// output_config.format, the same request shape the Python version sends.
package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"regexp"
	"strings"
	"time"
)

const (
	apiURL     = "https://api.anthropic.com/v1/messages"
	apiVersion = "2023-06-01"
)

// Request is one structured-output call.
type Request struct {
	System    string
	User      string
	Schema    map[string]any
	MaxTokens int
	Effort    string // "low", "medium", "high"; empty = API default
}

// Response is the first text block and why the model stopped.
type Response struct {
	Text       string
	StopReason string
}

// Client is what the agents depend on, so tests and evals can swap in a fake.
type Client interface {
	JSON(ctx context.Context, req Request) (Response, error)
}

// APIError is a non-2xx reply from the API.
type APIError struct {
	Status  int
	Type    string
	Message string
}

func (e *APIError) Error() string {
	return fmt.Sprintf("%d %s: %s", e.Status, e.Type, e.Message)
}

// Limited reports spend, rate-limit and overload errors, which the agent turns
// into a friendly "I'm at my limit" reply.
func Limited(err error) bool {
	var ae *APIError
	if errors.As(err, &ae) {
		switch ae.Status {
		case 402, 429, 529:
			return true
		}
		switch ae.Type {
		case "billing_error", "rate_limit_error", "overloaded_error":
			return true
		}
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "credit balance") || strings.Contains(msg, "usage limit") ||
		strings.Contains(msg, "spend") || errors.Is(err, context.DeadlineExceeded)
}

// Anthropic calls the real API.
type Anthropic struct {
	Key   string
	Model string
	HTTP  *http.Client
}

// New returns a client for the given key and model.
func New(key, model string) *Anthropic {
	return &Anthropic{Key: key, Model: model, HTTP: &http.Client{Timeout: 60 * time.Second}}
}

func (a *Anthropic) JSON(ctx context.Context, req Request) (Response, error) {
	outputConfig := map[string]any{"format": map[string]any{"type": "json_schema", "schema": req.Schema}}
	if req.Effort != "" {
		outputConfig["effort"] = req.Effort
	}
	body := map[string]any{
		"model":         a.Model,
		"max_tokens":    req.MaxTokens,
		"output_config": outputConfig,
		"messages":      []map[string]any{{"role": "user", "content": req.User}},
	}
	if req.System != "" {
		body["system"] = req.System
	}
	b, err := json.Marshal(body)
	if err != nil {
		return Response{}, err
	}
	hr, err := http.NewRequestWithContext(ctx, http.MethodPost, apiURL, bytes.NewReader(b))
	if err != nil {
		return Response{}, err
	}
	hr.Header.Set("x-api-key", a.Key)
	hr.Header.Set("anthropic-version", apiVersion)
	hr.Header.Set("content-type", "application/json")

	resp, err := a.HTTP.Do(hr)
	if err != nil {
		return Response{}, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))

	if resp.StatusCode/100 != 2 {
		var e struct {
			Error struct {
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		}
		_ = json.Unmarshal(raw, &e)
		return Response{}, &APIError{Status: resp.StatusCode, Type: e.Error.Type, Message: e.Error.Message}
	}
	var out struct {
		StopReason string `json:"stop_reason"`
		Content    []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return Response{}, fmt.Errorf("decode response: %w", err)
	}
	r := Response{StopReason: out.StopReason}
	for _, c := range out.Content {
		if c.Type == "text" {
			r.Text = c.Text
			break
		}
	}
	return r, nil
}

// KeyCheck makes one tiny structured-output call. Returns ok and one line to print.
func KeyCheck(ctx context.Context, c Client, model string) (bool, string) {
	schema := map[string]any{
		"type":                 "object",
		"properties":           map[string]any{"ok": map[string]any{"type": "boolean"}},
		"required":             []string{"ok"},
		"additionalProperties": false,
	}
	resp, err := c.JSON(ctx, Request{User: `Reply with {"ok": true}.`, Schema: schema, MaxTokens: 1000, Effort: "low"})
	if err != nil {
		return false, "Key check FAILED: " + explain(err, model)
	}
	if !json.Valid([]byte(resp.Text)) {
		return false, fmt.Sprintf("Key check FAILED: %s answered but not with JSON (stop_reason %s).", model, resp.StopReason)
	}
	return true, fmt.Sprintf("Key check OK: %s answered.", model)
}

func explain(err error, model string) string {
	d := Describe(err)
	var ae *APIError
	if errors.As(err, &ae) {
		switch ae.Status {
		case 401:
			return "the API key was rejected (401). Check ANTHROPIC_API_KEY. [" + d + "]"
		case 403:
			return fmt.Sprintf("this key isn't allowed to use %s (403). [%s]", model, d)
		case 404:
			return fmt.Sprintf("model %s isn't available to this key (404). Set FITCHECK_MODEL to another model. [%s]", model, d)
		case 402, 429:
			return fmt.Sprintf("rate limit or credit balance (status %d). [%s]", ae.Status, d)
		}
		return d
	}
	return "couldn't reach the Claude API. [" + d + "]"
}

var keyish = regexp.MustCompile(`sk-ant-[A-Za-z0-9_\-]+`)

// Describe is one line with the key redacted.
func Describe(err error) string {
	msg := err.Error()
	if k := os.Getenv("ANTHROPIC_API_KEY"); len(k) > 8 {
		msg = strings.ReplaceAll(msg, k, "[redacted]")
	}
	msg = strings.Join(strings.Fields(keyish.ReplaceAllString(msg, "[redacted]")), " ")
	if len(msg) > 300 {
		msg = msg[:297] + "..."
	}
	return fmt.Sprintf("%T: %s", err, msg)
}

// Log prints one line to stderr.
func Log(where, what string) {
	fmt.Fprintf(os.Stderr, "[fitcheck] %s: %s\n", where, what)
}

// LogError logs a failed Claude call; the reply to the caller stays generic.
func LogError(where string, err error) {
	Log(where, "Claude call failed: "+Describe(err))
}
