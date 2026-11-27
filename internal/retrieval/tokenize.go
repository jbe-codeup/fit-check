package retrieval

import (
	"regexp"
	"strings"
)

var stopwords = toSet(`a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having
he her here hers him himself his how i if in into is it its itself just me more most my myself no nor not
now of off on once only or other our ours out over own same she should so some such than that the their
theirs them then there these they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours tell give describe explain talk example share
candidate candidates anything something time ever also any much many
experience experienced know knows known work worked working use used using written write wrote shipped
production professional good great well really his him he's has have had done`)

// Synonyms is a small query-side map so recruiter phrasing lands on note phrasing.
// Keys are stemmed tokens.
var Synonyms = map[string][]string{
	"accomplishment": {"impact", "proudest", "result"},
	"achievement":    {"impact", "proudest", "result"},
	"proud":          {"proudest", "impact"},
	"mistake":        {"failure", "learn"},
	"fail":           {"failure", "mistake"},
	"weakness":       {"failure", "gap"},
	"conflict":       {"friction", "skeptic", "disagree"},
	"disagreement":   {"disagree", "convince", "skeptic"},
	"golang":         {"go"},
	"k8s":            {"kubernetes"},
	"llm":            {"ai", "mcp", "rag"},
	"genai":          {"ai", "rag", "llm"},
	"ci":             {"pipeline", "github", "actions", "jenkins"},
	"cd":             {"pipeline", "deploy"},
	"cicd":           {"pipeline", "github", "actions", "jenkins"},
	"lead":           {"leadership", "led", "owned"},
	"leadership":     {"led", "owned", "lead"},
	"mentor":         {"mentoring", "intern"},
	"school":         {"education", "university", "degree"},
	"college":        {"education", "university", "degree"},
	"degree":         {"education", "university"},
	"study":          {"education", "university", "degree"},
	"studi":          {"education", "university", "degree"},
	"migrate":        {"migration", "cutover", "move"},
	"migrat":         {"migration", "cutover", "move"},
	"cost":           {"cost", "saving", "cheaper"},
	"cheaper":        {"cost"},
	"scale":          {"throughput", "scale", "scaled", "requests", "peak"},
	"scal":           {"scale", "throughput", "peak"},
	"system":         {"service", "platform"},
	"retry":          {"retries", "idempotent", "duplicate", "twice"},
	"idempotency":    {"idempotent", "duplicate", "twice"},
	"monitor":        {"metrics", "alarms", "dashboard", "traces", "logs"},
	"observability":  {"metrics", "alarms", "dashboard", "traces", "logs"},
	"alert":          {"alarms", "page", "paging"},
	"coach":          {"mentor", "mentored", "pairing"},
	"incident":       {"outage", "postmortem", "incident"},
	"outage":         {"incident", "postmortem"},
	"own":            {"owned", "ownership"},
	"ownership":      {"owned", "own"},
	"test":           {"testing", "tests"},
	"language":       {"go", "python", "ruby", "java", "csharp", "javascript", "typescript", "elixir", "skills"},
	"languages":      {"go", "python", "ruby", "java", "csharp", "javascript", "typescript", "elixir", "skills"},
	"stack":          {"skills", "go", "python", "ruby", "aws"},
	"tech":           {"skills"},
	"skill":          {"skills"},
	"iac":            {"terraform"},
	"evaluat":        {"eval", "evaluation"},
	"evaluate":       {"eval", "evaluation"},
	"evaluation":     {"eval"},
	"infrastructure": {"terraform", "aws"},
	"debug":          {"debugged", "traced", "cause", "x-ray"},
	"debugg":         {"debug", "traced", "cause", "x-ray"},
	"troubleshoot":   {"debug", "traced", "cause"},
	"led":            {"lead", "leadership"},
	"on-call":        {"rotation", "pages", "runbook"},
}

var tokenRe = regexp.MustCompile(`[a-z0-9]+(?:[-+][a-z0-9]+)*`)

// Stem is a tiny suffix stripper, consistent for singular/plural.
func Stem(tok string) string {
	if len(tok) <= 4 {
		return tok
	}
	if strings.HasSuffix(tok, "ies") || strings.HasSuffix(tok, "ied") {
		return tok[:len(tok)-3] + "y"
	}
	for _, suf := range []string{"sses", "xes", "zes", "ches", "shes"} {
		if strings.HasSuffix(tok, suf) {
			return tok[:len(tok)-2]
		}
	}
	for _, suf := range []string{"ing", "ed", "s"} {
		if strings.HasSuffix(tok, suf) && !strings.HasSuffix(tok, "ss") && len(tok) > len(suf)+3 {
			return tok[:len(tok)-len(suf)]
		}
	}
	return tok
}

// Tokenize lowercases, splits, drops stopwords and stems.
func Tokenize(text string) []string {
	text = strings.ToLower(text)
	text = strings.ReplaceAll(text, "c#", "csharp")
	text = strings.ReplaceAll(text, "node.js", "nodejs")
	var out []string
	for _, t := range tokenRe.FindAllString(text, -1) {
		if !stopwords[t] && len(t) > 1 {
			out = append(out, Stem(t))
		}
	}
	return out
}

// Expand appends synonyms for each token.
func Expand(tokens []string) []string {
	out := append([]string(nil), tokens...)
	for _, t := range tokens {
		for _, s := range Synonyms[t] {
			out = append(out, Stem(s))
		}
	}
	return out
}

func toSet(words string) map[string]bool {
	m := map[string]bool{}
	for _, w := range strings.Fields(words) {
		m[w] = true
	}
	return m
}
