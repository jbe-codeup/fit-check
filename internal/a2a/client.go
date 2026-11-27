package a2a

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Client talks to any A2A agent over JSON-RPC, the way a third-party
// recruiting agent would. The interview panel uses it.
type Client struct {
	BaseURL string
	Token   string
	HTTP    *http.Client
}

// NewClient returns a client for an agent's base URL.
func NewClient(baseURL, token string) *Client {
	return &Client{BaseURL: strings.TrimRight(baseURL, "/"), Token: token, HTTP: &http.Client{Timeout: 90 * time.Second}}
}

// Card fetches the agent card.
func (c *Client) Card(ctx context.Context) (map[string]any, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+"/.well-known/agent-card.json", nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var card map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&card); err != nil {
		return nil, fmt.Errorf("agent card: %w", err)
	}
	return card, nil
}

// Send sends one message/send with a text part and an optional data part
// (for example {"intent": "ask_role"} or {"from": "eng"}) and returns the reply.
func (c *Client) Send(ctx context.Context, text string, data map[string]any, contextID string) (*Message, error) {
	parts := []Part{TextPart(text)}
	if len(data) > 0 {
		parts = append(parts, DataPart(data))
	}
	params, _ := json.Marshal(SendParams{Message: Message{
		Role: "user", MessageID: newID(), ContextID: contextID, Parts: parts,
	}})
	body, _ := json.Marshal(Request{JSONRPC: "2.0", ID: newID(), Method: "message/send", Params: params})

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("content-type", "application/json")
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	var out Response
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("a2a reply (HTTP %d): %w", resp.StatusCode, err)
	}
	if out.Error != nil {
		return nil, out.Error
	}
	if out.Result == nil {
		return nil, fmt.Errorf("a2a reply (HTTP %d) has no result", resp.StatusCode)
	}
	return out.Result, nil
}
