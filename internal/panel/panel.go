// Package panel is the interview panel: it reads a job, questions the
// candidate agent over A2A, and gives a verdict.
//
// This Go port has the scripted (no-key) panel only: questions come from
// demo/jobs.json and the verdict is a plain rule, Fit only if every must-have
// got a cited answer. The Python version (demo/recruiter.py) also has:
//
//   - TODO: a live scorecard written by Claude from the job description
//   - TODO: the live two-agent team loop (Hiring Manager + Senior Engineer each
//     propose ask / follow up / pass; most urgent move goes first; question cap)
//   - TODO: a follow-up probe when a technical answer has no numbers (MAX_PROBES)
//   - TODO: each agent's own read and an agreed or split verdict
//   - TODO: the web page and recordings (demo/server.py, demo/web/index.html)
package panel

import (
	"context"
	"encoding/json"
	"fmt"
	"os"

	"github.com/jbe-codeup/fit-check/internal/a2a"
)

// Member is one panel agent.
type Member struct {
	Name, Initials, Focus string
}

// Panel is the two interviewers, keyed by the "by" field in jobs.json.
var Panel = map[string]Member{
	"hm":  {"Hiring Manager Agent", "HM", "the role's owner: ownership, business impact, cross-team work, team fit"},
	"eng": {"Senior Engineer Agent", "SE", "senior-level depth: design trade-offs, failure modes, debugging under load, scale; probes thin answers"},
}

// Question is one scripted screening question and the scorecard row it checks.
type Question struct {
	Q           string `json:"q"`
	Requirement string `json:"requirement"`
	Must        bool   `json:"must"`
	By          string `json:"by"`
}

// Job is one entry of demo/jobs.json.
type Job struct {
	Label       string     `json:"label"`
	Title       string     `json:"title"`
	Company     string     `json:"company"`
	Description string     `json:"description"`
	Questions   []Question `json:"questions"`
	RoleFacts   []string   `json:"role_facts"`
}

// LoadJobs reads demo/jobs.json (keys like "fit" and "notfit").
func LoadJobs(path string) (map[string]Job, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var jobs map[string]Job
	return jobs, json.Unmarshal(b, &jobs)
}

// Row is one scorecard line after the interview.
type Row struct {
	Question
	Answer    string `json:"answer"`
	Status    string `json:"status"`
	Citations int    `json:"citations"`
	Met       bool   `json:"met"`
}

// Report is the outcome of one screening round.
type Report struct {
	Job       string `json:"job"`
	Agent     string `json:"agent"`
	Rows      []Row  `json:"rows"`
	TheirQ    string `json:"their_question"`
	OurAnswer string `json:"our_answer"`
	MustMet   int    `json:"must_met"`
	MustTotal int    `json:"must_total"`
	Fit       bool   `json:"fit"`
}

// Event is emitted as the interview runs, so a CLI or web page can stream it.
type Event struct {
	Who  string // "HM", "SE", "candidate", "panel"
	Text string
}

// Interview runs the scripted round against a candidate agent.
func Interview(ctx context.Context, c *a2a.Client, job Job, emit func(Event)) (Report, error) {
	if emit == nil {
		emit = func(Event) {}
	}
	card, err := c.Card(ctx)
	if err != nil {
		return Report{}, fmt.Errorf("find candidate agent: %w", err)
	}
	name, _ := card["name"].(string)
	rep := Report{Job: job.Title, Agent: name}
	emit(Event{"panel", fmt.Sprintf("Found %s via its agent card.", name)})

	var contextID string
	for _, q := range job.Questions {
		by := q.By
		if _, ok := Panel[by]; !ok {
			by = "hm"
		}
		emit(Event{Panel[by].Initials, q.Q})
		msg, err := c.Send(ctx, q.Q, map[string]any{"from": by}, contextID)
		if err != nil {
			return rep, err
		}
		contextID = msg.ContextID
		data := msg.Data()
		status, _ := data["status"].(string)
		cites, _ := data["citations"].([]any)
		row := Row{Question: q, Answer: msg.Text(), Status: status, Citations: len(cites)}
		row.Met = status == "answered" && len(cites) > 0
		emit(Event{"candidate", row.Answer})
		rep.Rows = append(rep.Rows, row)
		if q.Must {
			rep.MustTotal++
			if row.Met {
				rep.MustMet++
			}
		}
	}

	// Two-way: the candidate agent asks one question, answered from the job's facts.
	if msg, err := c.Send(ctx, "Do you have a question about the role?", map[string]any{"intent": "ask_role"}, contextID); err == nil {
		rep.TheirQ = msg.Text()
		emit(Event{"candidate", rep.TheirQ})
		if len(job.RoleFacts) > 0 {
			rep.OurAnswer = job.RoleFacts[0]
			emit(Event{"HM", rep.OurAnswer})
			_, _ = c.Send(ctx, rep.OurAnswer, map[string]any{"intent": "role_answer"}, contextID)
		}
	}

	rep.Fit = rep.MustTotal > 0 && rep.MustMet == rep.MustTotal
	verdict := "Not a fit"
	if rep.Fit {
		verdict = "Fit"
	}
	emit(Event{"panel", fmt.Sprintf("Verdict: %s (%d of %d must-haves).", verdict, rep.MustMet, rep.MustTotal)})
	return rep, nil
}
