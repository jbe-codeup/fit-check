// Package matching defines the interfaces, models, and baseline implementations
// for matching candidates to jobs and ranking them by fit.
package matching

import (
	"sort"
	"strings"

	"github.com/jbe-codeup/fit-check/internal/panel"
	"github.com/jbe-codeup/fit-check/internal/retrieval"
)

// Verdict constants representing match outcomes.
const (
	VerdictFit      = "Fit"
	VerdictNotAFit  = "Not a fit"
	VerdictBorder   = "Borderline"
)

// Job represents an open position with requirements.
type Job struct {
	ID          string           `json:"id"`
	Title       string           `json:"title"`
	Company     string           `json:"company"`
	Description string           `json:"description"`
	Questions   []panel.Question `json:"questions"`
	RoleFacts   []string         `json:"role_facts,omitempty"`
}

// Candidate represents a candidate profile with their parsed notes.
type Candidate struct {
	ID        string            `json:"id"`
	Name      string            `json:"name"`
	Role      string            `json:"role"`
	NotesDir  string            `json:"notes_dir"`
	Chunks    []retrieval.Chunk `json:"chunks"`
	FullText  string            `json:"full_text"`
}

// MatchResult is the result of evaluating a candidate against a single job.
type MatchResult struct {
	Score          float64  `json:"score"`           // Overall compatibility score (0.0 to 1.0)
	Verdict        string   `json:"verdict"`         // "Fit" or "Not a fit"
	Confidence     float64  `json:"confidence"`      // Confidence in the verdict (0.0 to 1.0)
	MustHavesMet   int      `json:"must_haves_met"`  // Number of must-have requirements satisfied
	MustHavesTotal int      `json:"must_haves_total"`// Total must-have requirements
	MatchedSkills  []string `json:"matched_skills"`  // Skills/requirements with strong evidence
	MissingSkills  []string `json:"missing_skills"`  // Skills/requirements lacking evidence
	Rationale      string   `json:"rationale"`       // Explanation for the match score
}

// JobRank associates a job with its match result for a candidate.
type JobRank struct {
	Job    Job         `json:"job"`
	Result MatchResult `json:"result"`
}

// CandidateRank associates a candidate with their match result for a job.
type CandidateRank struct {
	Candidate Candidate   `json:"candidate"`
	Result    MatchResult `json:"result"`
}

// Matcher is the core algorithm interface for candidate-to-job matching.
// This is the primary interface you will implement or refine during your coding session.
type Matcher interface {
	// Name returns the identifier of this matching algorithm.
	Name() string

	// Match evaluates fit between one candidate and one job.
	Match(candidate Candidate, job Job) MatchResult

	// RankJobs ranks a list of jobs for a given candidate, highest score first.
	RankJobs(candidate Candidate, jobs []Job) []JobRank

	// RankCandidates ranks a list of candidates for a given job, highest score first.
	RankCandidates(job Job, candidates []Candidate) []CandidateRank
}

// BaseMatcher provides default ranking utilities reusable by any Matcher implementation.
type BaseMatcher struct{}

// RankJobsDefault sorts jobs by Match result descending.
func RankJobsDefault(m Matcher, candidate Candidate, jobs []Job) []JobRank {
	ranks := make([]JobRank, len(jobs))
	for i, j := range jobs {
		ranks[i] = JobRank{Job: j, Result: m.Match(candidate, j)}
	}
	sort.SliceStable(ranks, func(i, j int) bool {
		return ranks[i].Result.Score > ranks[j].Result.Score
	})
	return ranks
}

// RankCandidatesDefault sorts candidates by Match result descending.
func RankCandidatesDefault(m Matcher, job Job, candidates []Candidate) []CandidateRank {
	ranks := make([]CandidateRank, len(candidates))
	for i, c := range candidates {
		ranks[i] = CandidateRank{Candidate: c, Result: m.Match(c, job)}
	}
	sort.SliceStable(ranks, func(i, j int) bool {
		return ranks[i].Result.Score > ranks[j].Result.Score
	})
	return ranks
}

// -----------------------------------------------------------------------------
// Baseline Matcher Implementation
// -----------------------------------------------------------------------------

// BaselineMatcher is an out-of-the-box rule & keyword overlap matcher.
// It serves as the baseline to measure custom algorithms against.
type BaselineMatcher struct {
	BaseMatcher
}

// NewBaselineMatcher creates an instance of the baseline matching algorithm.
func NewBaselineMatcher() *BaselineMatcher {
	return &BaselineMatcher{}
}

func (m *BaselineMatcher) Name() string {
	return "Keyword & Requirement Overlap Baseline"
}

func (m *BaselineMatcher) RankJobs(candidate Candidate, jobs []Job) []JobRank {
	return RankJobsDefault(m, candidate, jobs)
}

func (m *BaselineMatcher) RankCandidates(job Job, candidates []Candidate) []CandidateRank {
	return RankCandidatesDefault(m, job, candidates)
}

// Match inspects whether candidate career note chunks provide evidence
// for the job's must-have and nice-to-have requirements.
func (m *BaselineMatcher) Match(candidate Candidate, job Job) MatchResult {
	if len(job.Questions) == 0 {
		return MatchResult{
			Score:      0.5,
			Verdict:    VerdictBorder,
			Confidence: 0.5,
			Rationale:  "No specific requirements specified for job",
		}
	}

	mustTotal := 0
	mustMet := 0
	var matched []string
	var missing []string

	fullTextLower := strings.ToLower(candidate.FullText)

	for _, q := range job.Questions {
		if q.Must {
			mustTotal++
		}

		// Check requirement keywords against candidate notes
		req := strings.ToLower(q.Requirement)
		tokens := strings.Fields(strings.Map(func(r rune) rune {
			if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
				return r
			}
			return ' '
		}, req))

		foundScore := 0.0
		for _, tok := range tokens {
			if len(tok) <= 2 || isCommonWord(tok) {
				continue
			}
			if strings.Contains(fullTextLower, tok) {
				foundScore += 1.0
			}
		}

		// Consider matched if sufficient keywords exist in notes
		if foundScore >= 1.0 {
			matched = append(matched, q.Requirement)
			if q.Must {
				mustMet++
			}
		} else {
			missing = append(missing, q.Requirement)
		}
	}

	var score float64
	if mustTotal > 0 {
		score = float64(mustMet) / float64(mustTotal)
	} else if len(job.Questions) > 0 {
		score = float64(len(matched)) / float64(len(job.Questions))
	}

	verdict := VerdictNotAFit
	if mustTotal > 0 && mustMet == mustTotal {
		verdict = VerdictFit
	} else if mustTotal == 0 && score >= 0.7 {
		verdict = VerdictFit
	}

	return MatchResult{
		Score:          score,
		Verdict:        verdict,
		Confidence:     0.8,
		MustHavesMet:   mustMet,
		MustHavesTotal: mustTotal,
		MatchedSkills:  matched,
		MissingSkills:  missing,
		Rationale:      formatRationale(mustMet, mustTotal, verdict),
	}
}

func formatRationale(met, total int, verdict string) string {
	if verdict == VerdictFit {
		return "Candidate notes satisfy all required must-have job criteria."
	}
	return "Candidate notes lack evidence for one or more critical requirements."
}

func isCommonWord(w string) bool {
	switch w {
	case "and", "the", "for", "with", "from", "that", "this", "over", "into":
		return true
	}
	return false
}
