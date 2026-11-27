// Package config holds settings, all overridable by environment variables.
//
// FITCHECK_NOTES points at a folder of Markdown notes about one candidate. It
// defaults to the fictional sample candidate in sample_notes/. The folder may hold
// a candidate.json:
//
//	{"name": "...", "pronoun": "he|she|they", "role": "...", "contact": "reach out to ... on LinkedIn",
//	 "questions_for_role": ["What does on-call look like for this team?"]}
package config

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Config is everything read from the environment at startup.
type Config struct {
	Root      string
	NotesDir  string
	Build     string
	Index     string
	Model     string
	Threshold float64
	TopK      int
	APIKey    string
}

// Load reads .env files (shell wins), then the environment.
func Load() Config {
	root := findRoot()
	LoadDotenv(filepath.Join(root, ".env"), filepath.Join(root, "demo", ".env"))

	path := func(v string) string {
		if strings.HasPrefix(v, "~/") {
			if home, err := os.UserHomeDir(); err == nil {
				v = filepath.Join(home, v[2:])
			}
		}
		if filepath.IsAbs(v) {
			return v
		}
		return filepath.Join(root, v)
	}
	build := path(env("FITCHECK_BUILD", "build"))
	return Config{
		Root:      root,
		NotesDir:  path(env("FITCHECK_NOTES", "sample_notes")),
		Build:     build,
		Index:     path(env("FITCHECK_INDEX", filepath.Join(build, "index-go.json"))),
		Model:     env("FITCHECK_MODEL", "claude-haiku-5-5"),
		Threshold: envFloat("FITCHECK_THRESHOLD", 0.10),
		TopK:      envInt("FITCHECK_TOP_K", 5),
		APIKey:    os.Getenv("ANTHROPIC_API_KEY"),
	}
}

// Live reports whether Claude calls are enabled.
func (c Config) Live() bool { return c.APIKey != "" }

// Candidate is the person the notes are about.
type Candidate struct {
	Name             string
	First            string
	Role             string
	Contact          string
	Fictional        bool
	QuestionsForRole []string
	Subj, Obj, Pos   string
}

var pronouns = map[string][3]string{
	"he":   {"he", "him", "his"},
	"she":  {"she", "her", "her"},
	"they": {"they", "them", "their"},
}

// LoadCandidate reads candidate.json from the notes folder, with env overrides.
func LoadCandidate(notesDir string) Candidate {
	var data struct {
		Name             string   `json:"name"`
		Pronoun          string   `json:"pronoun"`
		Role             string   `json:"role"`
		Contact          string   `json:"contact"`
		Fictional        bool     `json:"fictional"`
		QuestionsForRole []string `json:"questions_for_role"`
	}
	if b, err := os.ReadFile(filepath.Join(notesDir, "candidate.json")); err == nil {
		_ = json.Unmarshal(b, &data)
	}
	name := first(os.Getenv("FITCHECK_CANDIDATE"), data.Name, "the candidate")
	p, ok := pronouns[data.Pronoun]
	if !ok {
		p = pronouns["they"]
	}
	firstName := name
	if name != "the candidate" {
		firstName = strings.Fields(name)[0]
	}
	qs := data.QuestionsForRole
	if len(qs) == 0 {
		qs = []string{"How big is the team, and what does on-call look like?"}
	}
	return Candidate{
		Name:             name,
		First:            firstName,
		Role:             data.Role,
		Contact:          first(os.Getenv("FITCHECK_CONTACT"), data.Contact, "reach out to "+name+" directly"),
		Fictional:        data.Fictional,
		QuestionsForRole: qs,
		Subj:             p[0], Obj: p[1], Pos: p[2],
	}
}

// LoadDotenv loads KEY=value lines into the environment. Variables already set
// win, and the first file that sets a key wins.
func LoadDotenv(files ...string) {
	for _, f := range files {
		fh, err := os.Open(f)
		if err != nil {
			continue
		}
		sc := bufio.NewScanner(fh)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" || strings.HasPrefix(line, "#") || !strings.Contains(line, "=") {
				continue
			}
			key, value, _ := strings.Cut(strings.TrimPrefix(line, "export "), "=")
			key, value = strings.TrimSpace(key), strings.TrimSpace(value)
			if len(value) > 1 && (value[0] == '"' || value[0] == '\'') && value[len(value)-1] == value[0] {
				value = value[1 : len(value)-1]
			} else if i := strings.Index(value, " #"); i >= 0 {
				value = strings.TrimSpace(value[:i])
			}
			if _, set := os.LookupEnv(key); key != "" && value != "" && !set {
				os.Setenv(key, value)
			}
		}
		fh.Close()
	}
}

// findRoot walks up from the working directory to the folder holding go.mod.
func findRoot() string {
	dir, err := os.Getwd()
	if err != nil {
		return "."
	}
	for d := dir; ; d = filepath.Dir(d) {
		if _, err := os.Stat(filepath.Join(d, "go.mod")); err == nil {
			return d
		}
		if filepath.Dir(d) == d {
			return dir
		}
	}
}

func env(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func envFloat(k string, def float64) float64 {
	if f, err := strconv.ParseFloat(os.Getenv(k), 64); err == nil {
		return f
	}
	return def
}

func envInt(k string, def int) int {
	if n, err := strconv.Atoi(os.Getenv(k)); err == nil {
		return n
	}
	return def
}

func first(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}
