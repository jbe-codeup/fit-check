package matching

import (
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

	matchers := []Matcher{
		NewBaselineMatcher(),
		NewWeightedTierMatcher(),
		NewSynonymTaxonomyMatcher(),
		NewBM25Matcher(),
		NewJaccardNGramMatcher(),
		NewCompositeMatcher(),
	}

	t.Logf("\n%-65s %-10s %-10s %-10s %-10s", "ALGORITHM", "ACCURACY", "F1-SCORE", "TOP-1", "LATENCY")
	t.Logf("%-65s %-10s %-10s %-10s %-10s", "-----------------------------------------------------------------", "----------", "----------", "----------", "----------")

	for _, m := range matchers {
		rep := bench.Run(m)
		t.Logf("%-65s %5.1f%%     %5.3f      %5.1f%%     %d µs",
			m.Name(), rep.Accuracy*100, rep.F1Score, rep.Top1Accuracy*100, rep.AvgLatencyUs)

		if rep.TotalPairs == 0 {
			t.Errorf("%s returned 0 pairs", m.Name())
		}
	}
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
