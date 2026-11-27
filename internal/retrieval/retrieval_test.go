package retrieval

import (
	"path/filepath"
	"reflect"
	"testing"
)

func TestStem(t *testing.T) {
	cases := map[string]string{
		"languages": "language", "language": "language", "studies": "study",
		"scaled": "scal", "debugging": "debugg", "process": "process", "go": "go",
	}
	for in, want := range cases {
		if got := Stem(in); got != want {
			t.Errorf("Stem(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestTokenizeDropsStopwordsAndKeepsCSharp(t *testing.T) {
	got := Tokenize("Tell me about the candidate's C# and Node.js work")
	want := []string{"csharp", "nodej"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Tokenize = %v, want %v", got, want)
	}
}

func TestSplitNoteCarriesHeadingPath(t *testing.T) {
	note := "# Project\n\nintro text that is long enough to keep around.\n\n## Results\n\np99 latency went from 900 ms to 120 ms after the rebuild.\n"
	chunks := SplitNote("Story", note)
	if len(chunks) != 2 {
		t.Fatalf("got %d chunks, want 2", len(chunks))
	}
	if chunks[1].Heading != "Project > Results" || chunks[1].ID != "Story#2" {
		t.Fatalf("second chunk = %+v", chunks[1])
	}
}

func TestSearchFindsTheRightNote(t *testing.T) {
	out := filepath.Join(t.TempDir(), "index.json")
	if _, err := BuildIndex("../../sample_notes", out); err != nil {
		t.Fatal(err)
	}
	r, err := Load(out, "Alex Test")
	if err != nil {
		t.Fatal(err)
	}
	hits := r.Search("How did they improve deploy reliability?", 5)
	if len(hits) == 0 || hits[0].Note != "Deploy Reliability" {
		t.Fatalf("top hit = %+v", hits)
	}
}
