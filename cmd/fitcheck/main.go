// Command fitcheck: fitcheck <ingest|ask|check|eval|serve|api|match-bench|interview> ...
//
// The Go port of `python -m fitcheck`. Run from the repo root (or anywhere
// below it); paths resolve relative to the folder holding go.mod.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/jbe-codeup/fit-check/internal/a2a"
	"github.com/jbe-codeup/fit-check/internal/answer"
	"github.com/jbe-codeup/fit-check/internal/api"
	"github.com/jbe-codeup/fit-check/internal/config"
	"github.com/jbe-codeup/fit-check/internal/evals"
	"github.com/jbe-codeup/fit-check/internal/llm"
	"github.com/jbe-codeup/fit-check/internal/matching"
	"github.com/jbe-codeup/fit-check/internal/panel"
	"github.com/jbe-codeup/fit-check/internal/retrieval"
)

const usage = `usage: fitcheck <command> [flags]

commands:
  ingest              split the notes by heading and build the index
  ask "<question>"    ask one question  [--json] [--dry-run]
  check               check that ANTHROPIC_API_KEY and the model work for live mode
  eval                run the retrieval eval set  [--generate] [--questions file]
  serve               run the candidate agent (A2A protocol)  [--port 8787]
  api                 run the REST API server  [--port 8080]
  match-bench         run candidate-job matching algorithm benchmark (evals/fit/pairs.json)
  interview [job]     scripted panel interviews the candidate agent over A2A
                      job: fit | notfit | both (default both)  [--url URL] [--agent-port 8787]
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, os.Args[1], os.Args[2:]); err != nil {
		var code exitCode
		if errors.As(err, &code) {
			os.Exit(int(code))
		}
		fmt.Fprintln(os.Stderr, "fitcheck:", err)
		os.Exit(1)
	}
}

type exitCode int

func (e exitCode) Error() string { return "exit " + strconv.Itoa(int(e)) }

func run(ctx context.Context, cmd string, args []string) error {
	cfg := config.Load()
	cand := config.LoadCandidate(cfg.NotesDir)
	fs := flag.NewFlagSet(cmd, flag.ExitOnError)

	switch cmd {
	case "ingest":
		fs.Parse(args)
		st, err := retrieval.BuildIndex(cfg.NotesDir, cfg.Index)
		if err != nil {
			return err
		}
		return printJSON(st)

	case "ask":
		asJSON := fs.Bool("json", false, "print the full result as JSON")
		dry := fs.Bool("dry-run", false, "never call the API")
		fs.Parse(reorder(fs, args))
		if fs.NArg() != 1 {
			return errors.New(`ask needs one question, e.g. fitcheck ask "Has the candidate mentored engineers?"`)
		}
		a, err := newAgent(cfg, cand, !*dry)
		if err != nil {
			return err
		}
		r := a.Ask(ctx, fs.Arg(0))
		if *asJSON {
			return printJSON(r)
		}
		fmt.Println(r.Answer)
		for _, c := range r.Citations {
			fmt.Printf("  source: %s > %s\n", c.Note, c.Section)
		}

	case "check":
		fs.Parse(args)
		if !cfg.Live() {
			fmt.Println("Key check skipped: ANTHROPIC_API_KEY isn't set, so fitcheck runs in no-key mode.")
			return exitCode(1)
		}
		ok, line := llm.KeyCheck(ctx, llm.New(cfg.APIKey, cfg.Model), cfg.Model)
		fmt.Println(line)
		if !ok {
			return exitCode(1)
		}

	case "eval":
		generate := fs.Bool("generate", false, "also run answer generation (uses ANTHROPIC_API_KEY)")
		qfile := fs.String("questions", os.Getenv("FITCHECK_EVALS"), "eval file (default evals/questions.json)")
		fs.Parse(args)
		if *qfile == "" {
			*qfile = filepath.Join(cfg.Root, "evals", "questions.json")
		}
		items, err := evals.Load(*qfile)
		if err != nil {
			return err
		}
		a, err := newAgent(cfg, cand, *generate)
		if err != nil {
			return err
		}
		if !evals.Run(ctx, a, items, *generate, os.Stdout, filepath.Base(*qfile)) {
			return exitCode(1)
		}

	case "serve":
		port := fs.Int("port", 8787, "port")
		fs.Parse(args)
		a, err := newAgent(cfg, cand, true)
		if err != nil {
			return err
		}
		return serve(ctx, cfg, a, *port)

	case "api":
		port := fs.Int("port", 8080, "port")
		fs.Parse(args)
		a, err := newAgent(cfg, cand, true)
		if err != nil {
			return err
		}
		return serveAPI(ctx, cfg, a, *port)

	case "match-bench":
		fs.Parse(args)
		bench, err := matching.LoadBenchmark(cfg.Root)
		if err != nil {
			return err
		}
		matcher := matching.NewBaselineMatcher()
		report := bench.Run(matcher)
		report.PrintReport(os.Stdout)
		return nil

	case "interview":
		url := fs.String("url", "", "candidate agent A2A base URL (default: start one locally)")
		agentPort := fs.Int("agent-port", 8787, "port for the local candidate agent")
		fs.Parse(reorder(fs, args))
		which := []string{"fit", "notfit"}
		if fs.NArg() > 0 && fs.Arg(0) != "both" {
			which = []string{fs.Arg(0)}
		}
		jobs, err := panel.LoadJobs(filepath.Join(cfg.Root, "demo", "jobs.json"))
		if err != nil {
			return err
		}
		if *url == "" {
			a, err := newAgent(cfg, cand, true)
			if err != nil {
				return err
			}
			ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", *agentPort))
			if err != nil {
				return err
			}
			srv := &http.Server{Handler: newServer(cfg, a)}
			go srv.Serve(ln)
			defer srv.Close()
			*url = "http://" + ln.Addr().String()
		}
		client := a2a.NewClient(*url, os.Getenv("FITCHECK_A2A_TOKEN"))
		for _, key := range which {
			job, ok := jobs[key]
			if !ok {
				return fmt.Errorf("no job %q in demo/jobs.json", key)
			}
			fmt.Printf("\n== %s: %s, %s ==\n", job.Label, job.Title, job.Company)
			if _, err := panel.Interview(ctx, client, job, func(e panel.Event) {
				fmt.Printf("[%s] %s\n", e.Who, e.Text)
			}); err != nil {
				return err
			}
		}

	case "-h", "--help", "help":
		fmt.Print(usage)
	default:
		fmt.Fprint(os.Stderr, usage)
		return exitCode(2)
	}
	return nil
}

// newAgent builds the candidate agent; live picks Claude when a key is set.
func newAgent(cfg config.Config, cand config.Candidate, live bool) (*answer.Agent, error) {
	var client llm.Client
	if live && cfg.Live() {
		client = llm.New(cfg.APIKey, cfg.Model)
	}
	return answer.New(cfg, cand, client)
}

func newServer(cfg config.Config, a *answer.Agent) *a2a.Server {
	perMin := 30
	if n, err := strconv.Atoi(os.Getenv("FITCHECK_RATE_LIMIT")); err == nil {
		perMin = n
	}
	logPath := os.Getenv("FITCHECK_LOG")
	if logPath == "" {
		logPath = filepath.Join(cfg.Build, "questions.log")
	}
	return a2a.NewServer(a, os.Getenv("FITCHECK_A2A_TOKEN"), perMin, logPath)
}

func serve(ctx context.Context, cfg config.Config, a *answer.Agent, port int) error {
	addr := fmt.Sprintf("127.0.0.1:%d", port)
	srv := &http.Server{Addr: addr, Handler: newServer(cfg, a), ReadHeaderTimeout: 10 * time.Second}
	mode := "no-key mode (quotes the notes, no model call)"
	if a.LLM != nil {
		mode = "Claude " + cfg.Model
	}
	fmt.Printf("Candidate agent for %s on http://%s  [%s]\n", a.Candidate.Name, addr, mode)
	fmt.Printf("Agent card: http://%s/.well-known/agent-card.json\n", addr)
	go func() {
		<-ctx.Done()
		shut, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		srv.Shutdown(shut)
	}()
	if err := srv.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func serveAPI(ctx context.Context, cfg config.Config, a *answer.Agent, port int) error {
	addr := fmt.Sprintf("127.0.0.1:%d", port)
	srv := &http.Server{
		Addr:              addr,
		Handler:           api.New(a, cfg),
		ReadHeaderTimeout: 10 * time.Second,
	}
	mode := "no-key mode (quotes the notes, no model call)"
	if a.LLM != nil {
		mode = "Claude " + cfg.Model
	}
	fmt.Printf("REST API server for %s on http://%s  [%s]\n", a.Candidate.Name, addr, mode)
	fmt.Printf("  Health:    http://%s/api/health\n", addr)
	fmt.Printf("  Candidate: http://%s/api/candidate\n", addr)
	fmt.Printf("  Search:    http://%s/api/search?q=lambda\n", addr)
	fmt.Printf("  Ask:       POST http://%s/api/ask\n", addr)
	go func() {
		<-ctx.Done()
		shut, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		srv.Shutdown(shut)
	}()
	if err := srv.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

// reorder moves flags (and their values) before positional args, so
// `ask "q" --json` and `interview fit --agent-port 8797` work too.
func reorder(fs *flag.FlagSet, args []string) []string {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if len(a) < 2 || a[0] != '-' {
			pos = append(pos, a)
			continue
		}
		flags = append(flags, a)
		name := strings.TrimLeft(a, "-")
		if strings.Contains(name, "=") {
			continue
		}
		f := fs.Lookup(name)
		isBool := false
		if f != nil {
			if bf, ok := f.Value.(interface{ IsBoolFlag() bool }); ok && bf.IsBoolFlag() {
				isBool = true
			}
		}
		if f != nil && !isBool && i+1 < len(args) {
			i++
			flags = append(flags, args[i])
		}
	}
	return append(flags, pos...)
}

func printJSON(v any) error {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	return enc.Encode(v)
}
