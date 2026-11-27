// Package a2a is the candidate agent as an A2A agent (Agent2Agent protocol,
// JSON-RPC transport), plus a small client the interview panel uses.
//
//	GET  /.well-known/agent-card.json   the agent card other agents discover
//	POST /                              JSON-RPC 2.0, method "message/send"
//
// A message may carry a data part {"intent": ...}:
//
//	(none)          a career question, answered from the notes with citations
//	"ask_role"      the recruiter invites a question; the agent asks one about the role
//	"role_answer"   the recruiter's answer to that question; the agent notes it for the candidate
//
// The reply is an A2A Message with a text part (the answer) and a data part
// (status, citations, disclosure), so a calling agent gets sources it can show.
package a2a

import "encoding/json"

// Part is a text or data part. Older clients send "type" instead of "kind".
type Part struct {
	Kind string         `json:"kind,omitempty"`
	Type string         `json:"type,omitempty"`
	Text string         `json:"text,omitempty"`
	Data map[string]any `json:"data,omitempty"`
}

func (p Part) kind() string {
	if p.Kind != "" {
		return p.Kind
	}
	return p.Type
}

// TextPart and DataPart build parts.
func TextPart(t string) Part         { return Part{Kind: "text", Text: t} }
func DataPart(d map[string]any) Part { return Part{Kind: "data", Data: d} }

// Message is an A2A message.
type Message struct {
	Kind      string `json:"kind,omitempty"`
	Role      string `json:"role"`
	MessageID string `json:"messageId"`
	ContextID string `json:"contextId,omitempty"`
	Parts     []Part `json:"parts"`
}

// Text joins the text parts.
func (m Message) Text() string {
	var s string
	for _, p := range m.Parts {
		if p.kind() == "text" && p.Text != "" {
			if s != "" {
				s += " "
			}
			s += p.Text
		}
	}
	return s
}

// Data returns the first data part, or an empty map.
func (m Message) Data() map[string]any {
	for _, p := range m.Parts {
		if p.kind() == "data" && p.Data != nil {
			return p.Data
		}
	}
	return map[string]any{}
}

// Request is a JSON-RPC 2.0 request.
type Request struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      any             `json:"id"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

// SendParams is the params of "message/send".
type SendParams struct {
	Message Message `json:"message"`
}

// Response is a JSON-RPC 2.0 response.
type Response struct {
	JSONRPC string    `json:"jsonrpc"`
	ID      any       `json:"id"`
	Result  *Message  `json:"result,omitempty"`
	Error   *RPCError `json:"error,omitempty"`
}

// RPCError is a JSON-RPC error object.
type RPCError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

func (e *RPCError) Error() string { return e.Message }

func rpcError(id any, code int, msg string) Response {
	return Response{JSONRPC: "2.0", ID: id, Error: &RPCError{Code: code, Message: msg}}
}
