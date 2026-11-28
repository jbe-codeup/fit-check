package matching

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/jbe-codeup/fit-check/internal/config"
	"github.com/jbe-codeup/fit-check/internal/panel"
	"github.com/jbe-codeup/fit-check/internal/retrieval"
)

// Pair represents one ground-truth evaluation example.
type Pair struct {
	ID         string `json:"id"`
	Candidate  string `json:"candidate"`
	Job        string `json:"job"`
	Verdict    string `json:"verdict"`
	Rationale  string `json:"rationale"`
	Borderline bool   `json:"borderline"`
}

// PairsDataset matches the structure of evals/fit/pairs.json.
type PairsDataset struct {
	Name        string            `json:"name"`
	Version     int               `json:"version"`
	Description string            `json:"description"`
	Candidates  map[string]string `json:"candidates"`
	JobsFile    string            `json:"jobs_file"`
	Pairs       []Pair            `json:"pairs"`
}

// PairResult records the evaluation of a single candidate-job pair.
type PairResult struct {
	Pair      Pair
	Predicted MatchResult
	Correct   bool
}

// BenchmarkReport compiles all performance and accuracy metrics.
type BenchmarkReport struct {
	MatcherName   string
	TotalPairs    int
	CorrectCount  int
	Accuracy      float64
	TruePositive  int
	FalsePositive int
	TrueNegative  int
	FalseNegative int
	Precision     float64
	Recall        float64
	F1Score       float64
	Top1Accuracy  float64
	MeanMRR       float64
	AvgLatencyUs  int64
	Duration      time.Duration
	PairResults   []PairResult
}

// Benchmark runs the candidate-job matching evaluation against the dataset.
type Benchmark struct {
	Candidates map[string]Candidate
	Jobs       map[string]Job
	Dataset    PairsDataset
}

// LoadBenchmark loads jobs, candidates, and ground-truth pairs from the repository.
func LoadBenchmark(repoRoot string) (*Benchmark, error) {
	pairsPath := filepath.Join(repoRoot, "evals", "fit", "pairs.json")
	pairsBytes, err := os.ReadFile(pairsPath)
	if err != nil {
		return nil, fmt.Errorf("read pairs.json: %w", err)
	}

	var ds PairsDataset
	if err := json.Unmarshal(pairsBytes, &ds); err != nil {
		return nil, fmt.Errorf("unmarshal pairs.json: %w", err)
	}

	// Load jobs
	jobsPath := filepath.Join(repoRoot, ds.JobsFile)
	jobsBytes, err := os.ReadFile(jobsPath)
	if err != nil {
		return nil, fmt.Errorf("read jobs file %s: %w", jobsPath, err)
	}

	var rawJobs map[string]struct {
		Title       string           `json:"title"`
		Company     string           `json:"company"`
		Description string           `json:"description"`
		Questions   []panel.Question `json:"questions"`
		RoleFacts   []string         `json:"role_facts"`
	}
	if err := json.Unmarshal(jobsBytes, &rawJobs); err != nil {
		return nil, fmt.Errorf("unmarshal jobs file: %w", err)
	}

	jobs := make(map[string]Job, len(rawJobs))
	for id, j := range rawJobs {
		jobs[id] = Job{
			ID:          id,
			Title:       j.Title,
			Company:     j.Company,
			Description: j.Description,
			Questions:   j.Questions,
			RoleFacts:   j.RoleFacts,
		}
	}

	// Load candidates
	candidates := make(map[string]Candidate, len(ds.Candidates))
	for candID, relDir := range ds.Candidates {
		absDir := filepath.Join(repoRoot, relDir)
		candMeta := config.LoadCandidate(absDir)

		// Read and combine notes
		fullText, chunks := loadCandidateNotes(absDir)
		candidates[candID] = Candidate{
			ID:       candID,
			Name:     candMeta.Name,
			Role:     candMeta.Role,
			NotesDir: absDir,
			Chunks:   chunks,
			FullText: fullText,
		}
	}

	return &Benchmark{
		Candidates: candidates,
		Jobs:       jobs,
		Dataset:    ds,
	}, nil
}

// Run executes the benchmark against a Matcher implementation.
func (b *Benchmark) Run(m Matcher) BenchmarkReport {
	start := time.Now()
	var results []PairResult
	var totalMatchTimeUs int64

	var tp, fp, tn, fn int

	for _, p := range b.Dataset.Pairs {
		cand, hasCand := b.Candidates[p.Candidate]
		job, hasJob := b.Jobs[p.Job]
		if !hasCand || !hasJob {
			continue
		}

		t0 := time.Now()
		pred := m.Match(cand, job)
		matchUs := time.Since(t0).Microseconds()
		totalMatchTimeUs += matchUs

		// Expected verdict
		expectedFit := p.Verdict == VerdictFit
		predictedFit := pred.Verdict == VerdictFit

		correct := expectedFit == predictedFit
		if predictedFit && expectedFit {
			tp++
		} else if predictedFit && !expectedFit {
			fp++
		} else if !predictedFit && !expectedFit {
			tn++
		} else {
			fn++
		}

		results = append(results, PairResult{
			Pair:      p,
			Predicted: pred,
			Correct:   correct,
		})
	}

	total := len(results)
	correct := tp + tn
	accuracy := 0.0
	if total > 0 {
		accuracy = float64(correct) / float64(total)
	}

	precision := 0.0
	if tp+fp > 0 {
		precision = float64(tp) / float64(tp+fp)
	}

	recall := 0.0
	if tp+fn > 0 {
		recall = float64(tp) / float64(tp+fn)
	}

	f1 := 0.0
	if precision+recall > 0 {
		f1 = 2 * (precision * recall) / (precision + recall)
	}

	// Calculate Ranking Metrics (Top-1 Accuracy & MRR)
	top1, mrr := b.evaluateRanking(m)

	avgLatency := int64(0)
	if total > 0 {
		avgLatency = totalMatchTimeUs / int64(total)
	}

	return BenchmarkReport{
		MatcherName:   m.Name(),
		TotalPairs:    total,
		CorrectCount:  correct,
		Accuracy:      accuracy,
		TruePositive:  tp,
		FalsePositive: fp,
		TrueNegative:  tn,
		FalseNegative: fn,
		Precision:     precision,
		Recall:        recall,
		F1Score:       f1,
		Top1Accuracy:  top1,
		MeanMRR:       mrr,
		AvgLatencyUs:  avgLatency,
		Duration:      time.Since(start),
		PairResults:   results,
	}
}

// evaluateRanking tests how well the matcher ranks relevant jobs for each candidate.
func (b *Benchmark) evaluateRanking(m Matcher) (top1Accuracy, meanMRR float64) {
	// Build ground truth lookup: candidateID -> set of Fit job IDs
	fitJobs := make(map[string]map[string]bool)
	for _, p := range b.Dataset.Pairs {
		if p.Verdict == VerdictFit {
			if fitJobs[p.Candidate] == nil {
				fitJobs[p.Candidate] = make(map[string]bool)
			}
			fitJobs[p.Candidate][p.Job] = true
		}
	}

	allJobsList := make([]Job, 0, len(b.Jobs))
	for _, j := range b.Jobs {
		allJobsList = append(allJobsList, j)
	}

	var totalCandidates int
	var top1Count int
	var sumRR float64

	for candID, cand := range b.Candidates {
		targetFits := fitJobs[candID]
		if len(targetFits) == 0 {
			continue
		}
		totalCandidates++

		ranked := m.RankJobs(cand, allJobsList)
		if len(ranked) == 0 {
			continue
		}

		// Top-1 check
		if targetFits[ranked[0].Job.ID] {
			top1Count++
		}

		// Reciprocal rank of first Fit job
		for rankIdx, r := range ranked {
			if targetFits[r.Job.ID] {
				sumRR += 1.0 / float64(rankIdx+1)
				break
			}
		}
	}

	if totalCandidates > 0 {
		top1Accuracy = float64(top1Count) / float64(totalCandidates)
		meanMRR = sumRR / float64(totalCandidates)
	}
	return top1Accuracy, meanMRR
}

// PrintReport formats and displays the benchmark scorecard to the output writer.
func (r *BenchmarkReport) PrintReport(w io.Writer) {
	fmt.Fprintln(w, "================================================================================")
	fmt.Fprintf(w, " Candiadte-Job Matcher Benchmark: %s\n", r.MatcherName)
	fmt.Fprintln(w, "================================================================================")
	fmt.Fprintf(w, "%-4s %-18s %-28s %-12s %-12s %s\n", "PASS", "CANDIDATE", "JOB", "PREDICTED", "EXPECTED", "SCORE")
	fmt.Fprintln(w, "--------------------------------------------------------------------------------")

	for _, res := range r.PairResults {
		status := "[OK]  "
		if !res.Correct {
			status = "[FAIL]"
		}
		fmt.Fprintf(w, "%-6s %-18s %-28s %-12s %-12s %.2f\n",
			status,
			truncate(res.Pair.Candidate, 18),
			truncate(res.Pair.Job, 28),
			res.Predicted.Verdict,
			res.Pair.Verdict,
			res.Predicted.Score,
		)
	}

	fmt.Fprintln(w, "--------------------------------------------------------------------------------")
	fmt.Fprintf(w, "Overall Accuracy : %d/%d (%.1f%%)\n", r.CorrectCount, r.TotalPairs, r.Accuracy*100)
	fmt.Fprintf(w, "Precision        : %.1f%%\n", r.Precision*100)
	fmt.Fprintf(w, "Recall           : %.1f%%\n", r.Recall*100)
	fmt.Fprintf(w, "F1-Score         : %.3f\n", r.F1Score)
	fmt.Fprintf(w, "Top-1 Accuracy   : %.1f%% (Best job placed at #1)\n", r.Top1Accuracy*100)
	fmt.Fprintf(w, "Mean MRR         : %.3f\n", r.MeanMRR)
	fmt.Fprintf(w, "Confusion Matrix : TP=%d | FP=%d | TN=%d | FN=%d\n", r.TruePositive, r.FalsePositive, r.TrueNegative, r.FalseNegative)
	fmt.Fprintf(w, "Avg Latency      : %d µs/match\n", r.AvgLatencyUs)
	fmt.Fprintf(w, "Total Time       : %v\n", r.Duration)
	fmt.Fprintln(w, "================================================================================")
}

func loadCandidateNotes(notesDir string) (string, []retrieval.Chunk) {
	entries, err := os.ReadDir(notesDir)
	if err != nil {
		return "", nil
	}

	var sb strings.Builder
	var chunks []retrieval.Chunk

	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(strings.ToLower(e.Name()), ".md") {
			continue
		}
		path := filepath.Join(notesDir, e.Name())
		b, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		text := string(b)
		sb.WriteString(text)
		sb.WriteString("\n\n")

		noteName := strings.TrimSuffix(e.Name(), ".md")
		chunks = append(chunks, retrieval.Chunk{
			ID:      noteName,
			Note:    noteName,
			Heading: noteName,
			Text:    text,
		})
	}

	return sb.String(), chunks
}

func truncate(s string, maxLen int) string {
	if len(s) > maxLen {
		return s[:maxLen-3] + "..."
	}
	return s
}
