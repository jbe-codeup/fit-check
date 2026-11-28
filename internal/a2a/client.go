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

// Client interacts with an A2A agent over JSON-RPC 2.0 (e.g. used by recruiter agents / panel).
type Client struct {
	BaseURL string
	Token   string
	HTTP    *http.Client
}

// NewClient creates a new A2A client targeting the given agent base URL.
func NewClient(baseURL, token string) *Client {
	return &Client{
		BaseURL: strings.TrimRight(baseURL, "/"),
		Token:   token,
		HTTP: &http.Client{
			Timeout: 90 * time.Second,
		},
	}
}

// Card fetches the agent's public discovery card (/.well-known/agent-card.json).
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

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("unexpected status %d fetching agent card", resp.StatusCode)
	}

	var card map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&card); err != nil {
		return nil, fmt.Errorf("decode agent card: %w", err)
	}
	return card, nil
}

// Send dispatches a message/send RPC call with text and optional data intent.
func (c *Client) Send(ctx context.Context, text string, data map[string]any, contextID string) (*Message, error) {
	parts := []Part{TextPart(text)}
	if len(data) > 0 {
		parts = append(parts, DataPart(data))
	}

	params, err := json.Marshal(SendParams{
		Message: Message{
			Role:      RoleUser,
			MessageID: newUUID(),
			ContextID: contextID,
			Parts:     parts,
		},
	})
	if err != nil {
		return nil, fmt.Errorf("marshal send params: %w", err)
	}

	reqBody, err := json.Marshal(Request{
		JSONRPC: "2.0",
		ID:      newUUID(),
		Method:  MethodMessageSend,
		Params:  params,
	})
	if err != nil {
		return nil, fmt.Errorf("marshal request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/", bytes.NewReader(reqBody))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if c.Token != "" {
		httpReq.Header.Set("Authorization", "Bearer "+c.Token)
	}

	resp, err := c.HTTP.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return nil, fmt.Errorf("read response body: %w", err)
	}

	var out Response
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("a2a reply (HTTP %d): %w", resp.StatusCode, err)
	}
	if out.Error != nil {
		return nil, out.Error
	}
	if out.Result == nil {
		return nil, fmt.Errorf("a2a reply (HTTP %d) missing result", resp.StatusCode)
	}

	return out.Result, nil
}
