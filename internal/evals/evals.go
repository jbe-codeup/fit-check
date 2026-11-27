// Package evals runs the retrieval eval set (evals/questions.json), the same
// checks as the Python `python -m fitcheck eval`:
//
//   - hit@k:        an expected note is in the top-k chunks for answerable questions
//   - pass rate:    answerable questions clear the "I don't know" threshold
//   - IDK accuracy: unanswerable questions fall below it (no model call at all)
//   - personal:     salary/family/etc. questions are redirected to the candidate
//
// With generate, it also runs answer generation and checks the status and that
// every citation points at an expected note.
package evals

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/jbe-codeup/fit-check/internal/answer"
)

// Item is one eval question.
type Item struct {
	Q      string   `json:"q"`
	Expect string   `json:"expect"` // answer | idk | personal
	Notes  []string `json:"notes"`
}

// Row is one graded question.
type Row struct {
	Item
	Got     string  `json:"got"`
	Top     float64 `json:"top"`
	TopNote string  `json:"top_note"`
	Pass    bool    `json:"pass"`

	GenStatus string `json:"gen_status,omitempty"`
	GenPass   bool   `json:"gen_pass,omitempty"`
	GenAnswer string `json:"gen_answer,omitempty"`
}

// Load reads an eval file.
func Load(path string) ([]Item, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var items []Item
	return items, json.Unmarshal(b, &items)
}

// Run grades every item and prints a table and a summary. It returns true when all pass.
func Run(ctx context.Context, a *answer.Agent, items []Item, generate bool, w io.Writer, name string) bool {
	fmt.Fprintf(w, "eval set: %s   notes: %s\n", name, filepath.Base(a.Cfg.NotesDir))
	var rows []Row
	ans, idk, pers, gen := [3]int{}, [2]int{}, [2]int{}, [2]int{}

	for _, it := range items {
		row := Row{Item: it}
		var notes []string
		if answer.Sensitive.MatchString(it.Q) {
			row.Got = "personal"
		} else {
			hits, ok := a.Retrieve(it.Q)
			row.Got = map[bool]string{true: "answer", false: "idk"}[ok]
			for _, h := range hits {
				notes = append(notes, h.Note)
			}
			if len(hits) > 0 {
				row.Top, row.TopNote = hits[0].Score, hits[0].Note
			}
		}
		hit := overlaps(it.Notes, notes)
		switch it.Expect {
		case "answer":
			ans[0]++
			ans[1] += b2i(hit)
			ans[2] += b2i(row.Got == "answer")
			row.Pass = hit && row.Got == "answer"
		case "idk":
			idk[0]++
			idk[1] += b2i(row.Got == "idk")
			row.Pass = row.Got == "idk"
		case "personal":
			pers[0]++
			pers[1] += b2i(row.Got == "personal")
			row.Pass = row.Got == "personal"
		}

		if generate {
			r := a.Ask(ctx, it.Q)
			want := map[string]string{"answer": answer.Answered, "idk": answer.IDK, "personal": answer.Personal}[it.Expect]
			citesOK := want != answer.Answered
			if len(r.Citations) > 0 {
				citesOK = true
				for _, c := range r.Citations {
					citesOK = citesOK && contains(it.Notes, c.Note)
				}
			}
			row.GenStatus, row.GenPass = r.Status, r.Status == want && citesOK
			row.GenAnswer = clip(r.Answer, 160)
			gen[0]++
			gen[1] += b2i(row.GenPass)
		}
		rows = append(rows, row)
	}

	fmt.Fprintf(w, "%-5s %-8s %-8s %6s  question  ->  top note\n", "pass", "expect", "got", "score")
	total := 0
	for _, r := range rows {
		mark := "MISS"
		if r.Pass {
			mark = "ok"
			total++
		}
		fmt.Fprintf(w, "%-5s %-8s %-8s %6.3f  %s  ->  %s\n", mark, r.Expect, r.Got, r.Top, r.Q, r.TopNote)
		if generate {
			gm := map[bool]string{true: "ok", false: "MISS"}[r.GenPass]
			fmt.Fprintf(w, "      generation: %s %s | %s\n", r.GenStatus, gm, r.GenAnswer)
		}
	}
	fmt.Fprintln(w)
	fmt.Fprintf(w, "threshold %g\n", a.Cfg.Threshold)
	fmt.Fprintf(w, "answerable: hit@%d %d/%d, cleared threshold %d/%d\n", a.Cfg.TopK, ans[1], ans[0], ans[2], ans[0])
	fmt.Fprintf(w, "unanswerable: correct \"I don't know\" %d/%d\n", idk[1], idk[0])
	fmt.Fprintf(w, "personal: redirected %d/%d\n", pers[1], pers[0])
	if generate {
		fmt.Fprintf(w, "generation: %d/%d matched status with valid citations\n", gen[1], gen[0])
	}
	fmt.Fprintf(w, "overall retrieval-stage pass: %d/%d\n", total, len(rows))
	return total == len(rows)
}

func overlaps(want, got []string) bool {
	for _, n := range got {
		if contains(want, n) {
			return true
		}
	}
	return false
}

func contains(xs []string, x string) bool {
	for _, v := range xs {
		if v == x {
			return true
		}
	}
	return false
}

func clip(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n])
	}
	return s
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}
