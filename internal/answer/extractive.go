package answer

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/jbe-codeup/fit-check/internal/retrieval"
)

// adjacent maps skill families the notes may not mention to a query for the
// nearest real experience. Used only after normal retrieval found nothing, so
// it can never turn a gap into a "yes".
var adjacent = []struct {
	rx    *regexp.Regexp
	query string
}{
	{regexp.MustCompile(`(?i)\b(profil\w*|instruments|app performance|performance tuning)\b`), "p99 latency went from"},
	{regexp.MustCompile(`(?i)\b(rust|java|scala|c\+\+|kotlin)\b`), "languages go python typescript"},
	{regexp.MustCompile(`(?i)\b(ios|swift\w*|xcode|uikit|core data|android|jetpack|mobile|iphone)\b`), "backend engineer event-driven services go python aws"},
	{regexp.MustCompile(`(?i)\b(kubernetes|k8s|helm|eks)\b`), "fresh containers github actions docker"},
}

var (
	digitRe     = regexp.MustCompile(`\d`)
	numsRe      = regexp.MustCompile(`\d+`)
	wantsNumRe  = regexp.MustCompile(`(?i)\b(scale|result|results|outcome|impact|measur\w*|metrics?|numbers?|how much|how many)\b`)
	goodHeading = regexp.MustCompile(`(?i)result|summary|skills`)
	summaryLine = regexp.MustCompile(`(?m)^\s*>?\s*Summary\s*$`)
	bulletRe    = regexp.MustCompile(`(?m)^\s*(?:[-*]|\d+\.)\s+`)
	headRe      = regexp.MustCompile(`(?m)^\s*(?:#+|>)\s*`)
	markRe      = regexp.MustCompile("[*_`“”\"]")
)

// nearest returns, for a skill the notes don't cover, the one note sentence closest to it.
func (a *Agent) nearest(q string) (string, Citation, bool) {
	for _, adj := range adjacent {
		if !adj.rx.MatchString(q) {
			continue
		}
		hits := a.Retriever.Search(adj.query, 3)
		if len(hits) == 0 || hits[0].Score < a.Cfg.Threshold {
			return "", Citation{}, false
		}
		terms := set(retrieval.Expand(retrieval.Tokenize(adj.query)))
		var best *candidate
		for _, h := range hits {
			for _, sent := range splitSentences(h.Text, false) {
				s := plain(sent)
				n := utf8.RuneCountInString(s)
				low := strings.ToLower(s)
				if n < 30 || n > 200 || strings.HasPrefix(low, "summary") || strings.HasPrefix(low, "fictional") {
					continue
				}
				score := float64(overlap(terms, s)) + 0.3*b2f(digitRe.MatchString(s)) + h.Score
				if best == nil || score > best.score {
					best = &candidate{score: score, s: s, h: h}
				}
			}
		}
		if best == nil {
			return "", Citation{}, false
		}
		return endSentence(best.s), citation(best.h), true
	}
	return "", Citation{}, false
}

type candidate struct {
	score   float64
	rank, i int
	s       string
	h       retrieval.Hit
}

// extractive is no-key mode: quote the 1-2 note sentences that best match the
// question, with citations. Nothing is generated, so it can't invent facts; it
// can only pick the wrong sentence.
func (a *Agent) extractive(q string, hits []retrieval.Hit) Result {
	terms := set(retrieval.Expand(retrieval.Tokenize(q)))
	wantsNumbers := wantsNumRe.MatchString(q)

	pool := append([]retrieval.Hit(nil), hits[:min(3, len(hits))]...)
	// A story's one-paragraph summary is usually the best short answer; add it to the pool.
	var summary *retrieval.Hit
	for _, c := range a.Retriever.Chunks {
		if c.Note == hits[0].Note && strings.HasPrefix(strings.TrimLeft(c.Text, "> "), "Summary") {
			summary = &retrieval.Hit{Chunk: c, Score: hits[0].Score}
			break
		}
	}
	if summary != nil {
		inPool := false
		for _, h := range pool {
			inPool = inPool || h.ID == summary.ID
		}
		if !inPool {
			pool = append(pool, *summary)
		}
	}

	var scored []candidate
	for rank, h := range pool {
		for i, sent := range splitSentences(h.Text, true) {
			s := plain(sent)
			n := utf8.RuneCountInString(s)
			hasDigit := digitRe.MatchString(s)
			minLen := 40
			if hasDigit {
				minLen = 25
			}
			low := strings.ToLower(s)
			if n < minLen || n > 320 || strings.HasSuffix(s, "?") ||
				strings.HasPrefix(low, "summary") || strings.HasPrefix(low, "competencies") || strings.HasPrefix(low, "good answer") {
				continue
			}
			ov := overlap(terms, s)
			if wantsNumbers && h.Note == hits[0].Note && hasDigit {
				ov++ // a number from the same story answers "how big / how well"
			}
			if ov == 0 {
				continue
			}
			numW, headW := 0.5, 0.3
			if wantsNumbers {
				numW, headW = 2.5, 1.0
			}
			isSummary := summary != nil && rank == len(pool)-1 && h.ID == summary.ID
			bonus := numW*b2f(hasDigit) + headW*b2f(goodHeading.MatchString(h.Heading)) + 1.0*b2f(isSummary)
			scored = append(scored, candidate{
				score: float64(ov) + bonus + h.Score - float64(min(rank, 3))*0.05, rank: rank, i: i, s: s, h: h,
			})
		}
	}
	if len(scored) == 0 {
		top := plain(hits[0].Text)
		if r := []rune(top); len(r) > 300 {
			top = string(r[:300])
		}
		scored = []candidate{{s: top, h: hits[0]}}
	}
	sort.SliceStable(scored, func(i, j int) bool { return scored[i].score > scored[j].score })

	best := scored[:1:1]
	for _, c := range scored[1:] {
		x, y := numSet(best[0].s), numSet(c.s)
		if c.s != best[0].s && !(len(y) > 0 && (subset(y, x) || subset(x, y))) {
			best = append(best, c) // skip a second sentence that only repeats the first one's numbers
			break
		}
	}
	if summary != nil && best[0].h.ID == summary.ID {
		// The summary is the strongest match: quote it whole, it's written to stand alone.
		var quoted []string
		for _, ln := range strings.Split(summary.Text, "\n") {
			if strings.HasPrefix(strings.TrimLeft(ln, " \t"), ">") {
				quoted = append(quoted, ln)
			}
		}
		whole := plain(summaryLine.ReplaceAllString(strings.Join(quoted, "\n"), ""))
		best = []candidate{{s: whole, h: *summary}}
	}
	sort.SliceStable(best, func(i, j int) bool {
		if best[i].rank != best[j].rank {
			return best[i].rank < best[j].rank
		}
		return best[i].i < best[j].i
	})

	var parts []string
	var cites []Citation
	seen := map[string]bool{}
	for _, c := range best {
		parts = append(parts, endSentence(c.s))
		if !seen[c.h.ID] {
			seen[c.h.ID] = true
			cites = append(cites, citation(c.h))
		}
	}
	r := a.result(Answered, fmt.Sprintf("%s's notes say: “%s”", a.Candidate.First, strings.Join(parts, " ")), cites, hits)
	r.Mode = "extractive"
	return r
}

// splitSentences splits on newlines and after . ! ? followed by whitespace.
// strict also allows one closing quote after the punctuation (dropped) and only
// splits when the next sentence starts with a capital or an opening quote.
// (Go's RE2 has no lookbehind, so this is a small scanner.)
func splitSentences(text string, strict bool) []string {
	var out []string
	for _, line := range strings.Split(text, "\n") {
		if line == "" {
			continue
		}
		rs := []rune(line)
		start := 0
		for i := 0; i < len(rs); i++ {
			if rs[i] != '.' && rs[i] != '!' && rs[i] != '?' {
				continue
			}
			end := i + 1
			j := end
			if strict && j < len(rs) && (rs[j] == '”' || rs[j] == '"') {
				j++
			}
			k := j
			for k < len(rs) && unicode.IsSpace(rs[k]) {
				k++
			}
			if k == j || k >= len(rs) {
				continue
			}
			if strict && !(unicode.IsUpper(rs[k]) && rs[k] < 128 || rs[k] == '“' || rs[k] == '"') {
				continue
			}
			out = append(out, string(rs[start:end]))
			start, i = k, k-1
		}
		out = append(out, string(rs[start:]))
	}
	return out
}

// plain strips Markdown bullets, headings, quotes and emphasis.
func plain(text string) string {
	text = bulletRe.ReplaceAllString(text, "")
	text = headRe.ReplaceAllString(text, "")
	text = markRe.ReplaceAllString(text, "")
	return strings.Join(strings.Fields(text), " ")
}

func endSentence(s string) string {
	if s == "" || strings.ContainsAny(s[len(s)-1:], ".!?") {
		return s
	}
	return s + "."
}

func overlap(terms map[string]bool, s string) int {
	n := 0
	for t := range set(retrieval.Tokenize(s)) {
		if terms[t] {
			n++
		}
	}
	return n
}

func set(xs []string) map[string]bool {
	m := make(map[string]bool, len(xs))
	for _, x := range xs {
		m[x] = true
	}
	return m
}

func numSet(s string) map[string]bool { return set(numsRe.FindAllString(s, -1)) }

func subset(a, b map[string]bool) bool {
	for k := range a {
		if !b[k] {
			return false
		}
	}
	return true
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}
