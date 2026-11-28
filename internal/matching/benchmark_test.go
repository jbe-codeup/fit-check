package matching

import (
	"bytes"
	"path/filepath"
	"testing"
)

func getRepoRoot(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatalf("resolve repo root: %v", err)
	}
	return root
}

func TestBenchmarkRun(t *testing.T) {
	root := getRepoRoot(t)
	bench, err := LoadBenchmark(root)
	if err != nil {
		t.Fatalf("failed to load benchmark: %v", err)
	}

	matcher := NewBaselineMatcher()
	report := bench.Run(matcher)

	var buf bytes.Buffer
	report.PrintReport(&buf)

	t.Log("\n" + buf.String())

	if report.TotalPairs == 0 {
		t.Fatal("expected pairs in benchmark, got 0")
	}

	if report.Accuracy <= 0.0 {
		t.Errorf("expected positive accuracy, got %f", report.Accuracy)
	}

	t.Logf("Baseline Matcher Accuracy: %.1f%%, F1: %.3f, Top-1: %.1f%%",
		report.Accuracy*100, report.F1Score, report.Top1Accuracy*100)
}

func TestRankingConsistency(t *testing.T) {
	root := getRepoRoot(t)
	bench, err := LoadBenchmark(root)
	if err != nil {
		t.Fatalf("load benchmark: %v", err)
	}

	cand, ok := bench.Candidates["sample-candidate"]
	if !ok {
		t.Fatal("missing sample-candidate")
	}

	var jobsList []Job
	for _, j := range bench.Jobs {
		jobsList = append(jobsList, j)
	}

	matcher := NewBaselineMatcher()
	ranked := matcher.RankJobs(cand, jobsList)

	if len(ranked) != len(jobsList) {
		t.Fatalf("expected %d ranked jobs, got %d", len(jobsList), len(ranked))
	}

	// Verify descending order
	for i := 1; i < len(ranked); i++ {
		if ranked[i].Result.Score > ranked[i-1].Result.Score {
			t.Errorf("ranking not sorted at index %d: %f > %f",
				i, ranked[i].Result.Score, ranked[i-1].Result.Score)
		}
	}
}

// -----------------------------------------------------------------------------
// Go Microbenchmarks (testing.B)
// Run with: go test -bench=. ./internal/matching -benchmem
// -----------------------------------------------------------------------------

func BenchmarkMatchSingle(b *testing.B) {
	root, _ := filepath.Abs("../..")
	bench, err := LoadBenchmark(root)
	if err != nil {
		b.Fatalf("failed to load benchmark: %v", err)
	}

	cand := bench.Candidates["sample-candidate"]
	job := bench.Jobs["principal-backend-go"]
	matcher := NewBaselineMatcher()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = matcher.Match(cand, job)
	}
}

func BenchmarkRankJobs(b *testing.B) {
	root, _ := filepath.Abs("../..")
	bench, err := LoadBenchmark(root)
	if err != nil {
		b.Fatalf("failed to load benchmark: %v", err)
	}

	cand := bench.Candidates["sample-candidate"]
	var jobsList []Job
	for _, j := range bench.Jobs {
		jobsList = append(jobsList, j)
	}

	matcher := NewBaselineMatcher()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = matcher.RankJobs(cand, jobsList)
	}
}

func BenchmarkFullDatasetEvaluation(b *testing.B) {
	root, _ := filepath.Abs("../..")
	bench, err := LoadBenchmark(root)
	if err != nil {
		b.Fatalf("failed to load benchmark: %v", err)
	}

	matcher := NewBaselineMatcher()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = bench.Run(matcher)
	}
}
