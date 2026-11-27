// Package retrieval is ingest + search. Standard library only.
//
// Notes are split by heading into chunks, each chunk becomes a sparse TF-IDF
// vector (a local "embedding" with no model download and no API key), and
// everything is written to one JSON index file. The index format matches the
// Python version's build/index.json.
package retrieval

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"
)

const MaxChunkChars = 1800

// Chunk is one heading section (or part of one) of a note.
type Chunk struct {
	ID      string             `json:"id"`
	Note    string             `json:"note"`
	Heading string             `json:"heading"`
	Text    string             `json:"text"`
	Vec     map[string]float64 `json:"vec,omitempty"`
}

// Hit is a chunk with its similarity to the query.
type Hit struct {
	Chunk
	Score float64 `json:"score"`
}

// Index is the on-disk file.
type Index struct {
	Version int                `json:"version"`
	Source  string             `json:"source"`
	IDF     map[string]float64 `json:"idf"`
	Chunks  []Chunk            `json:"chunks"`
}

// Stats is what BuildIndex reports.
type Stats struct {
	Chunks int    `json:"chunks"`
	Notes  int    `json:"notes"`
	Vocab  int    `json:"vocab"`
	Path   string `json:"path"`
}

var (
	headingRe = regexp.MustCompile(`^(#{1,6})\s+(.*)$`)
	paraRe    = regexp.MustCompile(`\n\s*\n`)
	junkRe    = regexp.MustCompile(`[\s#>*_-]`)
)

// SplitNote splits one note by heading and carries the heading path into each chunk.
func SplitNote(name, text string) []Chunk {
	type level struct {
		n int
		h string
	}
	var chunks []Chunk
	var path []level
	var buf []string

	flush := func() {
		body := strings.TrimSpace(strings.Join(buf, "\n"))
		if utf8.RuneCountInString(junkRe.ReplaceAllString(body, "")) < 25 {
			return
		}
		hs := make([]string, len(path))
		for i, l := range path {
			hs[i] = l.h
		}
		heading := strings.Join(hs, " > ")
		if heading == "" {
			heading = name
		}
		// Keep chunks small enough to cite precisely.
		var parts []string
		cur := ""
		for _, para := range paraRe.Split(body, -1) {
			if cur != "" && utf8.RuneCountInString(cur)+utf8.RuneCountInString(para) > MaxChunkChars {
				parts = append(parts, cur)
				cur = para
			} else if cur != "" {
				cur += "\n\n" + para
			} else {
				cur = para
			}
		}
		if cur != "" {
			parts = append(parts, cur)
		}
		for _, p := range parts {
			chunks = append(chunks, Chunk{
				ID: fmt.Sprintf("%s#%d", name, len(chunks)+1), Note: name, Heading: heading, Text: strings.TrimSpace(p),
			})
		}
	}

	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimRight(line, "\r")
		if m := headingRe.FindStringSubmatch(line); m != nil {
			flush()
			buf = nil
			n := len(m[1])
			kept := path[:0:0]
			for _, l := range path {
				if l.n < n {
					kept = append(kept, l)
				}
			}
			path = append(kept, level{n, strings.TrimSpace(m[2])})
		} else {
			buf = append(buf, line)
		}
	}
	flush()
	return chunks
}

// NoteFiles lists the Markdown notes in a folder, skipping README.md.
func NoteFiles(dir string) ([]string, error) {
	files, err := filepath.Glob(filepath.Join(dir, "*.md"))
	if err != nil {
		return nil, err
	}
	out := files[:0]
	for _, f := range files {
		if strings.ToLower(filepath.Base(f)) != "readme.md" {
			out = append(out, f)
		}
	}
	sort.Strings(out)
	return out, nil
}

// EnsureIndex rebuilds the index when it's missing, built from another folder, or older than a note.
func EnsureIndex(notesDir, out string) error {
	if st, err := os.Stat(out); err == nil {
		var meta struct {
			Source string `json:"source"`
		}
		if b, err := os.ReadFile(out); err == nil && json.Unmarshal(b, &meta) == nil {
			abs, _ := filepath.Abs(notesDir)
			files, _ := NoteFiles(notesDir)
			fresh := meta.Source == abs
			for _, f := range files {
				if fi, err := os.Stat(f); err == nil && fi.ModTime().After(st.ModTime()) {
					fresh = false
				}
			}
			if fresh {
				return nil
			}
		}
	}
	_, err := BuildIndex(notesDir, out)
	return err
}

// BuildIndex chunks every note, computes TF-IDF vectors and writes the index.
func BuildIndex(notesDir, out string) (Stats, error) {
	files, err := NoteFiles(notesDir)
	if err != nil {
		return Stats{}, err
	}
	var chunks []Chunk
	notes := map[string]bool{}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			return Stats{}, err
		}
		name := strings.TrimSuffix(filepath.Base(f), filepath.Ext(f))
		chunks = append(chunks, SplitNote(name, string(b))...)
		notes[name] = true
	}
	if len(chunks) == 0 {
		return Stats{}, fmt.Errorf("no notes found in %s; set FITCHECK_NOTES to a folder of Markdown notes", notesDir)
	}

	docs := make([][]string, len(chunks))
	df := map[string]int{}
	for i, c := range chunks {
		docs[i] = Tokenize(c.Note + " " + c.Heading + " " + c.Heading + " " + c.Text)
		seen := map[string]bool{}
		for _, t := range docs[i] {
			if !seen[t] {
				seen[t] = true
				df[t]++
			}
		}
	}
	n := float64(len(docs))
	idf := make(map[string]float64, len(df))
	for t, c := range df {
		idf[t] = math.Log((n+1)/float64(c+1)) + 1.0
	}
	for i := range chunks {
		chunks[i].Vec = vector(counts(docs[i]), idf, true)
	}

	abs, _ := filepath.Abs(notesDir)
	b, err := json.Marshal(Index{Version: 1, Source: abs, IDF: idf, Chunks: chunks})
	if err != nil {
		return Stats{}, err
	}
	if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
		return Stats{}, err
	}
	if err := os.WriteFile(out, b, 0o644); err != nil {
		return Stats{}, err
	}
	return Stats{Chunks: len(chunks), Notes: len(notes), Vocab: len(idf), Path: out}, nil
}

func counts(toks []string) map[string]int {
	tf := map[string]int{}
	for _, t := range toks {
		tf[t]++
	}
	return tf
}

// vector is a log-scaled, L2-normalised TF-IDF vector. round matches the
// Python index, which stores weights to 5 decimals.
func vector(tf map[string]int, idf map[string]float64, round bool) map[string]float64 {
	vec := map[string]float64{}
	var sq float64
	for t, c := range tf {
		w, ok := idf[t]
		if !ok {
			continue
		}
		v := (1 + math.Log(float64(c))) * w
		vec[t] = v
		sq += v * v
	}
	norm := math.Sqrt(sq)
	if norm == 0 {
		norm = 1
	}
	for t, v := range vec {
		v /= norm
		if round {
			v = math.Round(v*1e5) / 1e5
		}
		vec[t] = v
	}
	return vec
}

// Retriever searches a loaded index.
type Retriever struct {
	IDF    map[string]float64
	Chunks []Chunk
	ignore map[string]bool
}

var wordRe = regexp.MustCompile(`[a-z0-9]+`)

// Load reads an index file. ignore is usually the candidate's name: it says
// nothing about the topic of a question.
func Load(indexPath, ignore string) (*Retriever, error) {
	b, err := os.ReadFile(indexPath)
	if err != nil {
		return nil, err
	}
	var idx Index
	if err := json.Unmarshal(b, &idx); err != nil {
		return nil, fmt.Errorf("read %s: %w", indexPath, err)
	}
	r := &Retriever{IDF: idx.IDF, Chunks: idx.Chunks, ignore: map[string]bool{}}
	for _, t := range wordRe.FindAllString(strings.ToLower(ignore), -1) {
		r.ignore[Stem(t)] = true
		r.ignore[Stem(t)+"s"] = true
	}
	return r, nil
}

// Search returns the top k chunks by cosine similarity (only scores > 0).
func (r *Retriever) Search(question string, k int) []Hit {
	var toks []string
	for _, t := range Expand(Tokenize(question)) {
		if !r.ignore[t] {
			toks = append(toks, t)
		}
	}
	unseen := math.Log(float64(len(r.Chunks)+1)) + 1.0
	qidf := map[string]float64{}
	for _, t := range toks {
		if w, ok := r.IDF[t]; ok {
			qidf[t] = w
		} else {
			qidf[t] = unseen
		}
	}
	qvec := vector(counts(toks), qidf, true)

	var hits []Hit
	for _, c := range r.Chunks {
		var s float64
		for t, w := range qvec {
			s += w * c.Vec[t]
		}
		if s > 0 {
			hits = append(hits, Hit{Chunk: c, Score: math.Round(s*1e4) / 1e4})
		}
	}
	sort.SliceStable(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	if len(hits) > k {
		hits = hits[:k]
	}
	return hits
}
