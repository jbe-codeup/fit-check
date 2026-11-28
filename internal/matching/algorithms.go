// Package matching contains multiple algorithmic strategies for candidate-to-job matching.
// You can use these implementations to build benchmarks, comparisons, and live tests.
package matching

import (
	"fmt"
	"math"
	"regexp"
	"strings"
	"unicode"
)

// -----------------------------------------------------------------------------
// 1. Weighted Tier Matcher (Hard Gating on Must-Haves + Nice-to-Have Bonus)
// -----------------------------------------------------------------------------

// WeightedTierMatcher enforces a hard gate on must-haves: if any required skill
// is missing, the candidate cannot be marked as Fit, and nice-to-haves add a weighted bonus.
type WeightedTierMatcher struct {
	BaseMatcher
	MustWeight float64 // default 0.80
	NiceWeight float64 // default 0.20
}

// NewWeightedTierMatcher creates a new WeightedTierMatcher with standard weights.
func NewWeightedTierMatcher() *WeightedTierMatcher {
	return &WeightedTierMatcher{
		MustWeight: 0.80,
		NiceWeight: 0.20,
	}
}

func (m *WeightedTierMatcher) Name() string {
	return "Weighted Tier Matcher (Must-Have Gate + Nice-To-Have Bonus)"
}

func (m *WeightedTierMatcher) RankJobs(candidate Candidate, jobs []Job) []JobRank {
	return RankJobsDefault(m, candidate, jobs)
}

func (m *WeightedTierMatcher) RankCandidates(job Job, candidates []Candidate) []CandidateRank {
	return RankCandidatesDefault(m, job, candidates)
}

func (m *WeightedTierMatcher) Match(candidate Candidate, job Job) MatchResult {
	if len(job.Questions) == 0 {
		return MatchResult{Score: 0.5, Verdict: VerdictBorder, Confidence: 0.5}
	}

	mustTotal, mustMet := 0, 0
	niceTotal, niceMet := 0, 0
	var matched, missing []string

	fullTextLower := strings.ToLower(candidate.FullText)

	for _, q := range job.Questions {
		isMust := q.Must
		if isMust {
			mustTotal++
		} else {
			niceTotal++
		}

		if matchesRequirement(fullTextLower, q.Requirement) {
			matched = append(matched, q.Requirement)
			if isMust {
				mustMet++
			} else {
				niceMet++
			}
		} else {
			missing = append(missing, q.Requirement)
		}
	}

	mustRatio := 1.0
	if mustTotal > 0 {
		mustRatio = float64(mustMet) / float64(mustTotal)
	}

	niceRatio := 1.0
	if niceTotal > 0 {
		niceRatio = float64(niceMet) / float64(niceTotal)
	}

	// Composite score
	score := (m.MustWeight * mustRatio) + (m.NiceWeight * niceRatio)

	// Hard gate: every must-have must be met for a "Fit" verdict
	verdict := VerdictNotAFit
	if mustTotal > 0 && mustMet == mustTotal {
		verdict = VerdictFit
	} else if mustTotal == 0 && score >= 0.70 {
		verdict = VerdictFit
	}

	return MatchResult{
		Score:          score,
		Verdict:        verdict,
		Confidence:     0.85,
		MustHavesMet:   mustMet,
		MustHavesTotal: mustTotal,
		MatchedSkills:  matched,
		MissingSkills:  missing,
		Rationale: fmt.Sprintf(
			"Must-haves: %d/%d met. Nice-to-haves: %d/%d met. Overall weighted score: %.2f",
			mustMet, mustTotal, niceMet, niceTotal, score,
		),
	}
}

// -----------------------------------------------------------------------------
// 2. Skill Taxonomy & Synonym Graph Matcher (Semantic Alias Expansion)
// -----------------------------------------------------------------------------

// SkillTaxonomy defines canonical skill sets and their common aliases/synonyms.
var defaultTaxonomy = map[string][]string{
	"golang":      {"go", "golang", "goroutines", "channels"},
	"python":      {"python", "fastapi", "django", "flask", "pydantic"},
	"aws":         {"aws", "lambda", "sqs", "dynamodb", "s3", "cloudwatch", "iam", "serverless"},
	"k8s":         {"kubernetes", "k8s", "helm", "eks", "docker", "containers"},
	"ios":         {"swift", "swiftui", "uikit", "xcode", "instruments", "core data", "app store"},
	"android":     {"android", "kotlin", "jetpack", "compose"},
	"data":        {"postgres", "postgresql", "dbt", "snowflake", "bigquery", "sql", "warehouse"},
	"reliability": {"ci/cd", "ci", "cd", "deploy", "pipeline", "reliability", "monitoring", "datadog", "incident"},
	"leadership":  {"mentor", "mentored", "mentoring", "lead", "led", "leadership", "cross-team", "coaching"},
	"ai_tools":    {"llm", "llms", "rag", "mcp", "evals", "prompts"},
}

// SynonymTaxonomyMatcher normalizes requirements and candidate notes through
// a skill synonym taxonomy graph, eliminating vocabulary mismatch.
type SynonymTaxonomyMatcher struct {
	BaseMatcher
	Taxonomy map[string][]string
}

// NewSynonymTaxonomyMatcher builds a new taxonomy-backed matcher.
func NewSynonymTaxonomyMatcher() *SynonymTaxonomyMatcher {
	return &SynonymTaxonomyMatcher{Taxonomy: defaultTaxonomy}
}

func (m *SynonymTaxonomyMatcher) Name() string {
	return "Skill Taxonomy & Synonym Graph Matcher"
}

func (m *SynonymTaxonomyMatcher) RankJobs(candidate Candidate, jobs []Job) []JobRank {
	return RankJobsDefault(m, candidate, jobs)
}

func (m *SynonymTaxonomyMatcher) RankCandidates(job Job, candidates []Candidate) []CandidateRank {
	return RankCandidatesDefault(m, job, candidates)
}

func (m *SynonymTaxonomyMatcher) Match(candidate Candidate, job Job) MatchResult {
	if len(job.Questions) == 0 {
		return MatchResult{Score: 0.5, Verdict: VerdictBorder, Confidence: 0.5}
	}

	candidateSkills := m.extractCandidateSkills(candidate.FullText)

	mustTotal, mustMet := 0, 0
	var matched, missing []string

	for _, q := range job.Questions {
		if q.Must {
			mustTotal++
		}

		reqSkills := m.extractSkillsFromText(q.Requirement)
		if len(reqSkills) == 0 {
			// Fallback to literal check
			if matchesRequirement(strings.ToLower(candidate.FullText), q.Requirement) {
				matched = append(matched, q.Requirement)
				if q.Must {
					mustMet++
				}
			} else {
				missing = append(missing, q.Requirement)
			}
			continue
		}

		// Check if at least one canonical skill in requirement is covered
		covered := false
		for s := range reqSkills {
			if candidateSkills[s] {
				covered = true
				break
			}
		}

		if covered {
			matched = append(matched, q.Requirement)
			if q.Must {
				mustMet++
			}
		} else {
			missing = append(missing, q.Requirement)
		}
	}

	score := 0.0
	if mustTotal > 0 {
		score = float64(mustMet) / float64(mustTotal)
	}

	verdict := VerdictNotAFit
	if mustTotal > 0 && mustMet == mustTotal {
		verdict = VerdictFit
	}

	return MatchResult{
		Score:          score,
		Verdict:        verdict,
		Confidence:     0.90,
		MustHavesMet:   mustMet,
		MustHavesTotal: mustTotal,
		MatchedSkills:  matched,
		MissingSkills:  missing,
		Rationale:      fmt.Sprintf("Taxonomy match: %d/%d must-have skill clusters verified in notes.", mustMet, mustTotal),
	}
}

func (m *SynonymTaxonomyMatcher) extractSkillsFromText(text string) map[string]bool {
	found := make(map[string]bool)
	lower := strings.ToLower(text)
	for canonical, aliases := range m.Taxonomy {
		for _, alias := range aliases {
			if containsWord(lower, alias) {
				found[canonical] = true
				break
			}
		}
	}
	return found
}

func (m *SynonymTaxonomyMatcher) extractCandidateSkills(fullText string) map[string]bool {
	return m.extractSkillsFromText(fullText)
}

// -----------------------------------------------------------------------------
// 3. BM25 Probabilistic Retrieval Matcher (Term Saturation & Length Normalization)
// -----------------------------------------------------------------------------

// BM25Matcher scores match relevance using the BM25 probabilistic ranking model.
type BM25Matcher struct {
	BaseMatcher
	K1 float64 // Term saturation (typically 1.2 to 2.0)
	B  float64 // Length normalization (typically 0.75)
}

// NewBM25Matcher builds a new BM25 matching engine.
func NewBM25Matcher() *BM25Matcher {
	return &BM25Matcher{K1: 1.2, B: 0.75}
}

func (m *BM25Matcher) Name() string {
	return "BM25 Probabilistic Relevance Matcher"
}

func (m *BM25Matcher) RankJobs(candidate Candidate, jobs []Job) []JobRank {
	return RankJobsDefault(m, candidate, jobs)
}

func (m *BM25Matcher) RankCandidates(job Job, candidates []Candidate) []CandidateRank {
	return RankCandidatesDefault(m, job, candidates)
}

func (m *BM25Matcher) Match(candidate Candidate, job Job) MatchResult {
	if len(candidate.Chunks) == 0 || len(job.Questions) == 0 {
		return MatchResult{Score: 0.0, Verdict: VerdictNotAFit, Confidence: 0.5}
	}

	// Compute average chunk length
	totalLen := 0
	for _, c := range candidate.Chunks {
		totalLen += len(tokenize(c.Text))
	}
	avgDocLen := float64(totalLen) / float64(len(candidate.Chunks))
	if avgDocLen == 0 {
		avgDocLen = 1.0
	}

	mustTotal, mustMet := 0, 0
	var matched, missing []string

	for _, q := range job.Questions {
		if q.Must {
			mustTotal++
		}

		queryTerms := tokenize(q.Requirement)
		bestScore := 0.0

		// Find best chunk match via BM25
		for _, c := range candidate.Chunks {
			tokens := tokenize(c.Text)
			docLen := float64(len(tokens))

			tfMap := make(map[string]int)
			for _, t := range tokens {
				tfMap[t]++
			}

			score := 0.0
			for _, qt := range queryTerms {
				tf := float64(tfMap[qt])
				if tf > 0 {
					// Approximate IDF for candidate notes
					idf := math.Log(1.0 + float64(len(candidate.Chunks))/1.0)
					num := tf * (m.K1 + 1.0)
					den := tf + m.K1*(1.0-m.B+m.B*(docLen/avgDocLen))
					score += idf * (num / den)
				}
			}

			if score > bestScore {
				bestScore = score
			}
		}

		// Threshold for BM25 satisfaction
		if bestScore >= 1.5 {
			matched = append(matched, q.Requirement)
			if q.Must {
				mustMet++
			}
		} else {
			missing = append(missing, q.Requirement)
		}
	}

	score := 0.0
	if mustTotal > 0 {
		score = float64(mustMet) / float64(mustTotal)
	}

	verdict := VerdictNotAFit
	if mustTotal > 0 && mustMet == mustTotal {
		verdict = VerdictFit
	}

	return MatchResult{
		Score:          score,
		Verdict:        verdict,
		Confidence:     0.82,
		MustHavesMet:   mustMet,
		MustHavesTotal: mustTotal,
		MatchedSkills:  matched,
		MissingSkills:  missing,
		Rationale:      fmt.Sprintf("BM25 score: %d/%d must-haves met statistical relevance threshold.", mustMet, mustTotal),
	}
}

// -----------------------------------------------------------------------------
// 4. Character 3-Gram Jaccard Matcher (Fuzzy Typo & Inflection Tolerance)
// -----------------------------------------------------------------------------

// JaccardNGramMatcher calculates character 3-gram set intersection over union.
type JaccardNGramMatcher struct {
	BaseMatcher
	Threshold float64 // Jaccard similarity threshold (e.g. 0.25)
}

// NewJaccardNGramMatcher creates a fuzzy n-gram matcher.
func NewJaccardNGramMatcher() *JaccardNGramMatcher {
	return &JaccardNGramMatcher{Threshold: 0.20}
}

func (m *JaccardNGramMatcher) Name() string {
	return "Character 3-Gram Fuzzy Jaccard Matcher"
}

func (m *JaccardNGramMatcher) RankJobs(candidate Candidate, jobs []Job) []JobRank {
	return RankJobsDefault(m, candidate, jobs)
}

func (m *JaccardNGramMatcher) RankCandidates(job Job, candidates []Candidate) []CandidateRank {
	return RankCandidatesDefault(m, job, candidates)
}

func (m *JaccardNGramMatcher) Match(candidate Candidate, job Job) MatchResult {
	if len(job.Questions) == 0 {
		return MatchResult{Score: 0.5, Verdict: VerdictBorder}
	}

	mustTotal, mustMet := 0, 0
	var matched, missing []string

	for _, q := range job.Questions {
		if q.Must {
			mustTotal++
		}

		qGrams := makeTrigrams(q.Requirement)
		bestSim := 0.0

		for _, c := range candidate.Chunks {
			cGrams := makeTrigrams(c.Text)
			sim := jaccardSimilarity(qGrams, cGrams)
			if sim > bestSim {
				bestSim = sim
			}
		}

		if bestSim >= m.Threshold {
			matched = append(matched, q.Requirement)
			if q.Must {
				mustMet++
			}
		} else {
			missing = append(missing, q.Requirement)
		}
	}

	score := 0.0
	if mustTotal > 0 {
		score = float64(mustMet) / float64(mustTotal)
	}

	verdict := VerdictNotAFit
	if mustTotal > 0 && mustMet == mustTotal {
		verdict = VerdictFit
	}

	return MatchResult{
		Score:          score,
		Verdict:        verdict,
		Confidence:     0.80,
		MustHavesMet:   mustMet,
		MustHavesTotal: mustTotal,
		MatchedSkills:  matched,
		MissingSkills:  missing,
		Rationale:      fmt.Sprintf("3-Gram Jaccard match: %d/%d requirements satisfied fuzzy threshold.", mustMet, mustTotal),
	}
}

// -----------------------------------------------------------------------------
// 5. Composite Multi-Factor Matcher (Domain + Requirements + Evidence Depth)
// -----------------------------------------------------------------------------

// CompositeMatcher blends domain title alignment, requirement coverage,
// and evidence depth (presence of concrete metrics/numbers in notes).
type CompositeMatcher struct {
	BaseMatcher
}

// NewCompositeMatcher builds a multi-factor matcher.
func NewCompositeMatcher() *CompositeMatcher {
	return &CompositeMatcher{}
}

func (m *CompositeMatcher) Name() string {
	return "Composite Multi-Factor Matcher (Domain + Reqs + Metrics Depth)"
}

func (m *CompositeMatcher) RankJobs(candidate Candidate, jobs []Job) []JobRank {
	return RankJobsDefault(m, candidate, jobs)
}

func (m *CompositeMatcher) RankCandidates(job Job, candidates []Candidate) []CandidateRank {
	return RankCandidatesDefault(m, job, candidates)
}

var numberRegex = regexp.MustCompile(`\b\d+(?:\.\d+)?%?|\bp99\b|\bms\b|\bseconds?\b|\bmillion\b|\bthousand\b`)

func (m *CompositeMatcher) Match(candidate Candidate, job Job) MatchResult {
	// Factor 1: Domain/Title Alignment (20%)
	titleScore := domainAlignment(candidate.Role, job.Title)

	// Factor 2: Must-Have Requirement Coverage (60%)
	mustTotal, mustMet := 0, 0
	var matched, missing []string
	fullTextLower := strings.ToLower(candidate.FullText)

	for _, q := range job.Questions {
		if q.Must {
			mustTotal++
		}
		if matchesRequirement(fullTextLower, q.Requirement) {
			matched = append(matched, q.Requirement)
			if q.Must {
				mustMet++
			}
		} else {
			missing = append(missing, q.Requirement)
		}
	}
	reqScore := 1.0
	if mustTotal > 0 {
		reqScore = float64(mustMet) / float64(mustTotal)
	}

	// Factor 3: Evidence Depth Metric (20%): presence of concrete production metrics
	metricsCount := len(numberRegex.FindAllString(fullTextLower, -1))
	depthScore := math.Min(1.0, float64(metricsCount)/10.0)

	composite := (0.20 * titleScore) + (0.60 * reqScore) + (0.20 * depthScore)

	verdict := VerdictNotAFit
	if mustTotal > 0 && mustMet == mustTotal && titleScore >= 0.5 {
		verdict = VerdictFit
	}

	return MatchResult{
		Score:          composite,
		Verdict:        verdict,
		Confidence:     0.88,
		MustHavesMet:   mustMet,
		MustHavesTotal: mustTotal,
		MatchedSkills:  matched,
		MissingSkills:  missing,
		Rationale: fmt.Sprintf(
			"Composite breakdown: Domain=%.2f, Reqs=%.2f (%d/%d), MetricsDepth=%.2f. Final=%.2f",
			titleScore, reqScore, mustMet, mustTotal, depthScore, composite,
		),
	}
}

// -----------------------------------------------------------------------------
// Common Text Processing Utilities
// -----------------------------------------------------------------------------

func matchesRequirement(textLower, requirement string) bool {
	reqTokens := tokenize(requirement)
	found := 0
	for _, tok := range reqTokens {
		if len(tok) <= 2 || isCommonWord(tok) {
			continue
		}
		if strings.Contains(textLower, tok) {
			found++
		}
	}
	return found >= 1
}

func containsWord(text, word string) bool {
	idx := strings.Index(text, word)
	if idx == -1 {
		return false
	}
	// Check word boundaries
	leftOk := idx == 0 || !unicode.IsLetter(rune(text[idx-1]))
	rightIdx := idx + len(word)
	rightOk := rightIdx == len(text) || !unicode.IsLetter(rune(text[rightIdx]))
	return leftOk && rightOk
}

func tokenize(s string) []string {
	clean := strings.Map(func(r rune) rune {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return unicode.ToLower(r)
		}
		return ' '
	}, s)
	return strings.Fields(clean)
}

func makeTrigrams(s string) map[string]struct{} {
	grams := make(map[string]struct{})
	runes := []rune(strings.ToLower(s))
	for i := 0; i+3 <= len(runes); i++ {
		grams[string(runes[i:i+3])] = struct{}{}
	}
	return grams
}

func jaccardSimilarity(a, b map[string]struct{}) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0.0
	}
	intersection := 0
	for k := range a {
		if _, ok := b[k]; ok {
			intersection++
		}
	}
	union := len(a) + len(b) - intersection
	if union == 0 {
		return 0.0
	}
	return float64(intersection) / float64(union)
}

func domainAlignment(candRole, jobTitle string) float64 {
	cLower := strings.ToLower(candRole)
	jLower := strings.ToLower(jobTitle)

	// Check strong domain mismatch
	if strings.Contains(jLower, "ios") && !strings.Contains(cLower, "ios") && !strings.Contains(cLower, "mobile") {
		return 0.2
	}
	if strings.Contains(jLower, "data") && !strings.Contains(cLower, "data") && !strings.Contains(cLower, "analytics") {
		return 0.3
	}
	if strings.Contains(jLower, "backend") && strings.Contains(cLower, "backend") {
		return 1.0
	}
	return 0.7
}
