// Package a2a implements the candidate agent as an A2A agent (Agent2Agent protocol,
// JSON-RPC 2.0 transport), along with a client for recruiter / panel agents.
//
// Endpoints:
//
//	GET  /.well-known/agent-card.json   Agent card discovery (protocolVersion 0.3.0)
//	POST /                              JSON-RPC 2.0 endpoint (method "message/send")
//	POST /a2a                           Alias for the JSON-RPC endpoint
//	GET  /health                        Liveness / health check
//
// Message data intents supported:
//
//	(none)          Standard career question, answered from indexed career notes.
//	"ask_role"      Recruiter invites candidate questions; agent returns a question about the role.
//	"role_answer"   Recruiter answers candidate question; agent records/notes the response.
package a2a

import "encoding/json"

// Standard JSON-RPC 2.0 error codes.
const (
	CodeParseError     = -32700
	CodeInvalidRequest = -32600
	CodeMethodNotFound = -32601
	CodeInvalidParams  = -32602
	CodeInternalError  = -32603

	// A2A protocol-specific error codes.
	CodeUnauthorized = -32001
	CodeRateLimited  = -32002
)

// Standard JSON-RPC method names and intents.
const (
	MethodMessageSend = "message/send"

	IntentAskRole    = "ask_role"
	IntentRoleAnswer = "role_answer"

	RoleUser  = "user"
	RoleAgent = "agent"
)

// Part represents a text or data segment of an A2A message.
// Compatible with both A2A "kind" (spec v0.3.0) and legacy "type" keys.
type Part struct {
	Kind string         `json:"kind,omitempty"`
	Type string         `json:"type,omitempty"`
	Text string         `json:"text,omitempty"`
	Data map[string]any `json:"data,omitempty"`
}

// kind returns the resolved part type ("text" or "data").
func (p Part) kind() string {
	if p.Kind != "" {
		return p.Kind
	}
	return p.Type
}

// TextPart constructs a new text part.
func TextPart(text string) Part {
	return Part{Kind: "text", Text: text}
}

// DataPart constructs a new structured data part.
func DataPart(data map[string]any) Part {
	return Part{Kind: "data", Data: data}
}

// Message is an A2A protocol message.
type Message struct {
	Kind      string `json:"kind,omitempty"`
	Role      string `json:"role"`
	MessageID string `json:"messageId"`
	ContextID string `json:"contextId,omitempty"`
	Parts     []Part `json:"parts"`
}

// Text extracts and joins all text parts separated by a space.
func (m Message) Text() string {
	var out string
	for _, p := range m.Parts {
		if p.kind() == "text" && p.Text != "" {
			if out != "" {
				out += " "
			}
			out += p.Text
		}
	}
	return out
}

// Data returns the first data payload map in parts, or an empty map if none.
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

// SendParams defines the parameters for the "message/send" method.
type SendParams struct {
	Message Message `json:"message"`
}

// Response is a JSON-RPC 2.0 response wrapper.
type Response struct {
	JSONRPC string    `json:"jsonrpc"`
	ID      any       `json:"id"`
	Result  *Message  `json:"result,omitempty"`
	Error   *RPCError `json:"error,omitempty"`
}

// RPCError is a standard JSON-RPC 2.0 error object.
type RPCError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

func (e *RPCError) Error() string {
	return e.Message
}

// rpcError constructs a standard JSON-RPC error response.
func rpcError(id any, code int, msg string) Response {
	return Response{
		JSONRPC: "2.0",
		ID:      id,
		Error:   &RPCError{Code: code, Message: msg},
	}
}
