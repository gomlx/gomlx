// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package commandline

import (
	"context"
	"flag"
	"fmt"
	"html"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/train"
	"github.com/gomlx/gomlx/ml/train/optimizer"
	"github.com/gomlx/gomlx/support/fsutil"
	"github.com/pkg/errors"
)

// PerfettoUIURL is the web URL for opening Chrome Trace / Perfetto timeline files.
const PerfettoUIURL = "https://ui.perfetto.dev/"

// ProfileFlags holds standard GoMLX command-line profiling flags created by [CreateProfileFlags].
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type ProfileFlags struct {
	// Mode selects the profiling collection mode:
	//   - "" / "off" / "none": disabled
	//   - "ops": deterministic per-op timing + timeline for 1 step/execution after warm-up
	//            (automatically forces train_steps = warmup + steps in training loops)
	//   - "intra_op": same as "ops", plus intra-op worker chunk spans in Perfetto
	//   - "cpu": Go 100 Hz CPU sampling profiler with GoMLX scope/source stack rewriting
	//            during normal training/execution
	//   - "all": combines deterministic op/timeline + Go CPU sampling
	Mode string

	// Output is the output file path or base filename prefix (e.g., "/tmp/my_prof").
	// If empty when Mode is enabled, defaults to "gomlx_profile".
	Output string

	// Format is a comma-separated list of output formats: "auto", "summary", "pprof", "trace"
	// (aliases: "perfetto", "chrome", "markdown").
	Format string

	// View selects how reports are organized:
	//   - "scopes_source" (default): model scopes at top, Go source file:line underneath
	//   - "source_scopes": Go source file:line at top, model scopes underneath
	//   - "scopes": model scopes only
	//   - "source": Go source code lines only
	//   - "ops": flat by backend OpType
	View string

	// Warmup is the number of warm-up steps/executions to skip before recording (default 1).
	Warmup int

	// Steps overrides the number of steps/executions to profile (0 = mode default:
	// 1 for "ops"/"intra_op", unlimited for "cpu"/"all").
	Steps int

	// Serve, when true and a Chrome/Perfetto trace file is written, starts a local
	// stdlib HTTP server with CORS headers and prints a direct one-click Perfetto UI link.
	Serve bool
}

var (
	defaultProfileFlagsMu sync.RWMutex
	defaultProfileFlags   *ProfileFlags
)

// CreateProfileFlags registers the standard GoMLX profiling flags on the default flag.CommandLine
// and returns the bound *ProfileFlags. It also sets the registered flags as the default returned
// by [ActiveProfileFlags] and used by [AttachDefaultProfiler].
//
// Call before flag.Parse().
//
// Standard flags registered:
//   - -profile: collection mode ("", "ops", "intra_op", "cpu", "all")
//   - -profile_output: output file path or base prefix (default "gomlx_profile")
//   - -profile_format: output formats ("auto", "summary", "pprof", "trace")
//   - -profile_view: report grouping ("scopes_source", "source_scopes", "scopes", "source", "ops")
//   - -profile_warmup: warm-up steps/executions to skip before recording (default 1)
//   - -profile_steps: number of steps/executions to profile (0 = mode default)
//   - -profile_serve: serve generated trace locally with a one-click https://ui.perfetto.dev/ link
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func CreateProfileFlags() *ProfileFlags {
	return CreateProfileFlagsOn(flag.CommandLine)
}

// CreateProfileFlagsOn registers the standard GoMLX profiling flags on the given FlagSet.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func CreateProfileFlagsOn(fs *flag.FlagSet) *ProfileFlags {
	pf := &ProfileFlags{}
	fs.StringVar(&pf.Mode, "profile", "",
		`Enable GoMLX profiling (EXPERIMENTAL): `+
			`"ops" (deterministic per-op timing & Perfetto timeline for 1 step after warmup; forces train_steps=warmup+1), `+
			`"intra_op" (same as "ops" with per-worker intra-op spans), `+
			`"cpu" (Go 100Hz CPU sampling with GoMLX scope/source stack rewriting during normal training), `+
			`"all" (both op/timeline and Go CPU sampling), or "" (disabled).`)
	fs.StringVar(&pf.Output, "profile_output", "",
		`Output file path or prefix for profile reports (defaults to "gomlx_profile" when -profile is set).`)
	fs.StringVar(&pf.Format, "profile_format", "auto",
		`Comma-separated profile output formats: "auto", "summary", "pprof", "trace" (aliases: "perfetto", "chrome").`)
	fs.StringVar(&pf.View, "profile_view", "scopes_source",
		`Report organization: "scopes_source" (scopes -> source file:line), "source_scopes" (source -> scopes), `+
			`"scopes" (scopes only), "source" (source code lines only), or "ops" (flat by backend OpType).`)
	fs.IntVar(&pf.Warmup, "profile_warmup", 1,
		`Number of warm-up steps/executions to skip before profiling begins.`)
	fs.IntVar(&pf.Steps, "profile_steps", 0,
		`Number of steps/executions to profile (0 = mode default: 1 for "ops"/"intra_op", full run for "cpu"/"all").`)
	fs.BoolVar(&pf.Serve, "profile_serve", false,
		`Serve generated Chrome/Perfetto trace over local HTTP and print a direct one-click https://ui.perfetto.dev/ link.`)

	defaultProfileFlagsMu.Lock()
	defaultProfileFlags = pf
	defaultProfileFlagsMu.Unlock()
	return pf
}

// ActiveProfileFlags returns the *ProfileFlags registered by [CreateProfileFlags] if profiling
// is enabled, or nil otherwise.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func ActiveProfileFlags() *ProfileFlags {
	defaultProfileFlagsMu.RLock()
	pf := defaultProfileFlags
	defaultProfileFlagsMu.RUnlock()
	if pf == nil || !pf.Enabled() {
		return nil
	}
	return pf
}

// Enabled reports whether a profiling mode has been selected.
func (pf *ProfileFlags) Enabled() bool {
	if pf == nil {
		return false
	}
	m := strings.ToLower(strings.TrimSpace(pf.Mode))
	return m != "" && m != "off" && m != "none" && m != "false"
}

func (pf *ProfileFlags) normalizedMode() (string, error) {
	m := strings.ToLower(strings.TrimSpace(pf.Mode))
	switch m {
	case "", "off", "none", "false":
		return "", nil
	case "ops", "op", "deterministic", "timeline":
		return "ops", nil
	case "intra_op", "intraop", "intra-op":
		return "intra_op", nil
	case "cpu", "sampling", "gocpu":
		return "cpu", nil
	case "all", "both":
		return "all", nil
	default:
		return "", errors.Errorf("unknown -profile mode %q (expected \"ops\", \"intra_op\", \"cpu\", \"all\", or \"\")", pf.Mode)
	}
}

// IsSingleStepDeterministic reports whether the selected mode is Type A deterministic
// per-op profiling ("ops" or "intra_op") which bounds execution to Warmup + Steps.
func (pf *ProfileFlags) IsSingleStepDeterministic() bool {
	m, err := pf.normalizedMode()
	return err == nil && (m == "ops" || m == "intra_op")
}

// EffectiveSteps returns the number of steps/executions to record (0 = unlimited).
func (pf *ProfileFlags) EffectiveSteps() int {
	if pf.Steps > 0 {
		return pf.Steps
	}
	if pf.IsSingleStepDeterministic() {
		return 1
	}
	return 0
}

// EffectiveWarmup returns the non-negative warm-up count.
func (pf *ProfileFlags) EffectiveWarmup() int {
	if pf.Warmup < 0 {
		return 0
	}
	return pf.Warmup
}

// HierarchyOrder parses -profile_view into a [profile.HierarchyOrder].
func (pf *ProfileFlags) HierarchyOrder() (profile.HierarchyOrder, error) {
	switch strings.ToLower(strings.TrimSpace(pf.View)) {
	case "", "scopes_source", "scopes_then_source", "scope_source":
		return profile.ScopesThenSource, nil
	case "source_scopes", "source_then_scopes", "code_scopes":
		return profile.SourceThenScopes, nil
	case "scopes", "scope", "scopes_only", "tags":
		return profile.ScopesOnly, nil
	case "source", "sources", "source_only", "code", "line", "lines":
		return profile.SourceOnly, nil
	case "ops", "op", "optype":
		return profile.ScopesThenSource, nil
	default:
		return profile.ScopesThenSource, errors.Errorf(
			"unknown -profile_view %q (expected \"scopes_source\", \"source_scopes\", \"scopes\", \"source\", or \"ops\")", pf.View)
	}
}

// SummaryGroupMode parses -profile_view into a [profile.SummaryGroupMode].
func (pf *ProfileFlags) SummaryGroupMode() (profile.SummaryGroupMode, error) {
	switch strings.ToLower(strings.TrimSpace(pf.View)) {
	case "", "scopes_source", "scopes_then_source", "scope_source", "scopes", "scope", "scopes_only", "tags":
		return profile.GroupByScope, nil
	case "source_scopes", "source_then_scopes", "code_scopes", "source", "sources", "source_only", "code", "line", "lines":
		return profile.GroupBySource, nil
	case "ops", "op", "optype":
		return profile.GroupByOpType, nil
	default:
		return profile.GroupByScope, errors.Errorf(
			"unknown -profile_view %q (expected \"scopes_source\", \"source_scopes\", \"scopes\", \"source\", or \"ops\")", pf.View)
	}
}

type parsedFormats struct {
	summary bool
	pprof   bool
	trace   bool
}

func (pf *ProfileFlags) parseFormats(mode string) (parsedFormats, error) {
	raw := strings.ToLower(strings.TrimSpace(pf.Format))
	if raw == "" || raw == "auto" {
		switch mode {
		case "cpu":
			return parsedFormats{summary: true, pprof: true}, nil
		default:
			return parsedFormats{summary: true, pprof: true, trace: true}, nil
		}
	}
	var res parsedFormats
	for part := range strings.SplitSeq(raw, ",") {
		switch strings.TrimSpace(part) {
		case "":
		case "summary", "markdown", "md", "table":
			res.summary = true
		case "pprof", "pb", "pb.gz":
			res.pprof = true
		case "trace", "perfetto", "chrome", "json", "json.gz":
			res.trace = true
		case "all":
			res.summary, res.pprof, res.trace = true, true, true
		default:
			return res, errors.Errorf("unknown -profile_format %q (expected \"auto\", \"summary\", \"pprof\", \"trace\")", part)
		}
	}
	return res, nil
}

// Setup validates the flags and, when profiling is enabled, turns on GoMLX build-time
// annotations via [graph.SetDefaultAnnotations](true). Call right after flag.Parse(),
// before creating or compiling any graphs.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (pf *ProfileFlags) Setup() error {
	if !pf.Enabled() {
		return nil
	}
	mode, err := pf.normalizedMode()
	if err != nil {
		return err
	}
	if _, err := pf.HierarchyOrder(); err != nil {
		return err
	}
	if _, err := pf.parseFormats(mode); err != nil {
		return err
	}
	graph.SetDefaultAnnotations(true)
	return nil
}

// ApplyToStore calls [ProfileFlags.Setup] and, when in deterministic per-op mode
// ("ops" or "intra_op") and store defines a "train_steps" hyperparameter, adjusts
// "train_steps" to globalStep + warmup + profileSteps (e.g., 2 when starting from 0
// with default warmup=1, steps=1) so training runs exactly enough steps to warm up
// and profile one step.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (pf *ProfileFlags) ApplyToStore(store *model.Store) error {
	if err := pf.Setup(); err != nil {
		return err
	}
	if !pf.Enabled() || store == nil {
		return nil
	}
	if pf.IsSingleStepDeterministic() {
		if _, found := store.GetParam("train_steps"); found {
			globalStep := int(optimizer.GetGlobalStep(store))
			targetSteps := globalStep + pf.EffectiveWarmup() + pf.EffectiveSteps()
			store.SetParam("train_steps", targetSteps)
			fmt.Printf("[GoMLX Profile] mode=%q: forcing train_steps=%d (global_step=%d + warmup=%d + profile_steps=%d)\n",
				pf.Mode, targetSteps, globalStep, pf.EffectiveWarmup(), pf.EffectiveSteps())
		}
	}
	return nil
}

// buildProfiler constructs a configured *profile.Profiler for backend according to pf.
func (pf *ProfileFlags) buildProfiler(backend compute.Backend, manageWindowInLoop bool) (*profile.Profiler, string, error) {
	mode, err := pf.normalizedMode()
	if err != nil {
		return nil, "", err
	}
	prof := profile.New(backend)
	caps := backend.Capabilities().Profiling

	switch mode {
	case "ops":
		prof.CollectOps(true)
		if caps.Timeline {
			prof.CollectTimeline(profile.TimelineOps)
		}
	case "intra_op":
		prof.CollectOps(true)
		if caps.Timeline {
			prof.CollectTimeline(profile.TimelineIntraOp)
		}
	case "cpu":
		prof.CollectOps(caps.OpTimers || caps.Timeline)
		prof.CollectGoCPU(true)
	case "all":
		prof.CollectOps(true)
		if caps.Timeline {
			prof.CollectTimeline(profile.TimelineOps)
		}
		prof.CollectGoCPU(true)
	}

	if !caps.Annotations {
		prof.RequireAnnotations(false)
	}

	if !manageWindowInLoop {
		prof.SkipWarmup(pf.EffectiveWarmup())
		if steps := pf.EffectiveSteps(); steps > 0 {
			prof.MaxExecutions(steps)
		}
	}
	return prof, mode, nil
}

// AttachToLoop attaches profiling to a [train.Loop] (handling warm-up skip, step markers,
// pausing after target steps in deterministic mode, and exporting reports on loop completion).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (pf *ProfileFlags) AttachToLoop(loop *train.Loop, backend compute.Backend) error {
	if !pf.Enabled() || loop == nil || backend == nil {
		return nil
	}
	if err := pf.Setup(); err != nil {
		return err
	}
	prof, mode, err := pf.buildProfiler(backend, true)
	if err != nil {
		return err
	}

	warmup := pf.EffectiveWarmup()
	maxSteps := pf.EffectiveSteps()
	var stepsCompleted int
	var profStarted bool

	loop.OnStart("gomlx_profiler", -100, func(loop *train.Loop, ds train.Dataset) error {
		stepsCompleted = 0
		if warmup == 0 {
			if err := prof.Start(); err != nil {
				return err
			}
			prof.MarkStep(fmt.Sprintf("train_step_%d", loop.LoopStep))
		} else {
			if err := prof.StartPaused(); err != nil {
				return err
			}
		}
		profStarted = true
		return nil
	})

	// Pause as early as possible (priority -1000) once the target profiled step finishes
	// so post-step hooks (progress bar printing, evaluation, checkpointing) are excluded.
	loop.OnStep("gomlx_profiler_pause", -1000, func(loop *train.Loop, metrics []*tensors.Tensor) error {
		if !profStarted {
			return nil
		}
		stepsCompleted++
		if stepsCompleted > warmup {
			recorded := stepsCompleted - warmup
			if maxSteps > 0 && recorded >= maxSteps {
				prof.Pause()
			}
		}
		return nil
	})

	// Resume / mark the next step as late as possible (priority 1000) after the previous step's
	// OnStep hooks (such as progress bar printing) have completed.
	loop.OnStep("gomlx_profiler_resume", 1000, func(loop *train.Loop, metrics []*tensors.Tensor) error {
		if !profStarted {
			return nil
		}
		if stepsCompleted == warmup {
			prof.Resume()
			prof.MarkStep(fmt.Sprintf("train_step_%d", loop.LoopStep+1))
			return nil
		}
		if stepsCompleted > warmup {
			recorded := stepsCompleted - warmup
			if maxSteps <= 0 || recorded < maxSteps {
				prof.MarkStep(fmt.Sprintf("train_step_%d", loop.LoopStep+1))
			}
		}
		return nil
	})

	loop.OnEnd("gomlx_profiler", 100, func(loop *train.Loop, metrics []*tensors.Tensor) error {
		if !profStarted {
			return nil
		}
		profStarted = false
		report, err := prof.Stop()
		if err != nil {
			return err
		}
		return pf.exportReport(report, mode)
	})
	return nil
}

// AttachDefaultProfiler attaches the *ProfileFlags registered by [CreateProfileFlags] to loop
// if profiling is enabled; otherwise it is a no-op.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func AttachDefaultProfiler(loop *train.Loop, backend compute.Backend) error {
	pf := ActiveProfileFlags()
	if pf == nil {
		return nil
	}
	return pf.AttachToLoop(loop, backend)
}

// ProfileSession manages a profiling session for non-training programs (such as inference
// benchmarks) started via [ProfileFlags.Start].
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type ProfileSession struct {
	flags   *ProfileFlags
	mode    string
	prof    *profile.Profiler
	stopped bool
}

// Start begins a profiling session on backend for inference/benchmark workloads
// (without a train.Loop). Always pair with `defer session.Finish()`.
// If profiling is disabled, returns a safe no-op session.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (pf *ProfileFlags) Start(backend compute.Backend) (*ProfileSession, error) {
	if !pf.Enabled() {
		return &ProfileSession{flags: pf}, nil
	}
	if err := pf.Setup(); err != nil {
		return nil, err
	}
	prof, mode, err := pf.buildProfiler(backend, false)
	if err != nil {
		return nil, err
	}
	if err := prof.Start(); err != nil {
		return nil, err
	}
	return &ProfileSession{
		flags: pf,
		mode:  mode,
		prof:  prof,
	}, nil
}

// Enabled reports whether this session is actively profiling.
func (s *ProfileSession) Enabled() bool {
	return s != nil && s.prof != nil
}

// MarkStep tags subsequent executions with a logical step name in Perfetto traces.
func (s *ProfileSession) MarkStep(name string) {
	if s != nil && s.prof != nil {
		s.prof.MarkStep(name)
	}
}

// Done reports true when a bounded deterministic profiling session (e.g. -profile=ops)
// has finished recording its requested executions and callers can exit early.
func (s *ProfileSession) Done() bool {
	if s == nil || s.prof == nil || s.flags == nil {
		return false
	}
	return s.flags.EffectiveSteps() > 0 && !s.prof.IsActive()
}

// Finish stops the profiler, exports all requested reports, and prints pprof / Perfetto links.
func (s *ProfileSession) Finish() error {
	if s == nil || s.prof == nil || s.stopped {
		return nil
	}
	s.stopped = true
	report, err := s.prof.Stop()
	if err != nil {
		return err
	}
	return s.flags.exportReport(report, s.mode)
}

func (pf *ProfileFlags) resolveOutputBase() (string, error) {
	out := strings.TrimSpace(pf.Output)
	if out == "" {
		out = "gomlx_profile"
	}
	out, err := fsutil.ReplaceTildeInDir(out)
	if err != nil {
		return "", errors.Wrapf(err, "failed to expand -profile_output %q", pf.Output)
	}
	return out, nil
}

func stripKnownProfileExt(path string) string {
	lower := strings.ToLower(path)
	for _, ext := range []string{".pb.gz", ".json.gz", ".pprof", ".pb", ".json", ".md", ".txt"} {
		if strings.HasSuffix(lower, ext) {
			return path[:len(path)-len(ext)]
		}
	}
	return path
}

func (pf *ProfileFlags) exportReport(report *profile.Report, mode string) error {
	formats, err := pf.parseFormats(mode)
	if err != nil {
		return err
	}
	hierarchy, err := pf.HierarchyOrder()
	if err != nil {
		return err
	}
	summaryGroup, err := pf.SummaryGroupMode()
	if err != nil {
		return err
	}
	rawOut, err := pf.resolveOutputBase()
	if err != nil {
		return err
	}
	base := stripKnownProfileExt(rawOut)
	lowerRaw := strings.ToLower(rawOut)

	if formats.summary {
		summary := report.Summary().GroupBy(summaryGroup).String()
		fmt.Println()
		fmt.Println(summary)
		if strings.HasSuffix(lowerRaw, ".md") || strings.HasSuffix(lowerRaw, ".txt") {
			if err := os.WriteFile(rawOut, []byte(summary), 0o644); err != nil {
				return errors.Wrapf(err, "failed to write summary to %q", rawOut)
			}
			fmt.Printf("[GoMLX Profile] Summary written to: %s\n", rawOut)
		}
	}

	if formats.pprof {
		writeOps := mode == "ops" || mode == "intra_op" || mode == "all" || !report.HasGoCPUProfile()
		writeCPU := report.HasGoCPUProfile()

		if writeOps && len(report.NodeRecords()) > 0 {
			opsPath := base + "_ops.pb.gz"
			if !writeCPU && !formats.trace && (strings.HasSuffix(lowerRaw, ".pb.gz") || strings.HasSuffix(lowerRaw, ".pprof")) {
				opsPath = rawOut
			}
			if err := report.OpsPProf().Hierarchy(hierarchy).Save(opsPath); err != nil {
				return err
			}
			absPath, _ := filepath.Abs(opsPath)
			fmt.Printf("[GoMLX Profile] Ops pprof saved to: %s\n", absPath)
			fmt.Printf("                Inspect with: go tool pprof -http=:8080 %s\n", opsPath)
		}

		if writeCPU {
			cpuPath := base + "_cpu.pb.gz"
			if !writeOps && !formats.trace && (strings.HasSuffix(lowerRaw, ".pb.gz") || strings.HasSuffix(lowerRaw, ".pprof")) {
				cpuPath = rawOut
			}
			if err := report.GoCPUPProf().Hierarchy(hierarchy).Save(cpuPath); err != nil {
				return err
			}
			absPath, _ := filepath.Abs(cpuPath)
			fmt.Printf("[GoMLX Profile] Go CPU pprof saved to: %s\n", absPath)
			fmt.Printf("                Inspect with: go tool pprof -http=:8080 %s\n", cpuPath)
		}
	}

	var tracePath string
	if formats.trace && report.HasTimeline() {
		tracePath = base + "_trace.json.gz"
		if strings.HasSuffix(lowerRaw, ".json") || strings.HasSuffix(lowerRaw, ".json.gz") {
			tracePath = rawOut
		}
		if err := report.ChromeTrace().Save(tracePath); err != nil {
			return err
		}
		absPath, _ := filepath.Abs(tracePath)
		fmt.Printf("[GoMLX Profile] Perfetto / Chrome Trace saved to: %s\n", absPath)
		if !pf.Serve {
			fmt.Printf("                Open %s and load %s (or re-run with -profile_serve for a direct link)\n",
				PerfettoUIURL, absPath)
		}
	}

	if pf.Serve && tracePath != "" {
		return serveTraceForPerfetto(tracePath)
	}
	return nil
}

// PerfettoDefaultPort is the localhost port permitted by Perfetto UI's Content Security Policy
// for direct ?url= fetches (matching Perfetto's official open_trace_in_ui tool).
const PerfettoDefaultPort = 9001

const perfettoLauncherHTML = `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>GoMLX Profile — Open in Perfetto UI</title>
  <style>
    body, html {
      margin: 0;
      width: 100%;
      height: 100%;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      background: #1e1e1e;
      color: #f0f0f0;
      font-family: system-ui, -apple-system, sans-serif;
      gap: 16px;
      text-align: center;
    }
    .meta { color: #aaa; font-size: 14px; }
    #open-btn {
      padding: 12px 24px;
      font-size: 16px;
      font-weight: 600;
      color: #fff;
      background: #1a73e8;
      border: none;
      border-radius: 6px;
      cursor: pointer;
    }
    #open-btn:hover { background: #1765cc; }
    a { color: #8ab4f8; font-size: 14px; }
  </style>
</head>
<body data-ui-url="{{UI_URL}}" data-ui-origin="{{UI_ORIGIN}}" data-fname="{{FNAME}}" data-trace-path="{{TRACE_PATH}}">
  <div id="status">Opening Perfetto UI...</div>
  <div class="meta">{{FNAME}} ({{SIZE_BYTES}} bytes)</div>
  <button id="open-btn" type="button">Open in Perfetto UI</button>
  <a href="{{TRACE_PATH}}" download="{{FNAME}}">Download trace file</a>
  <script>
    const { uiUrl, uiOrigin, fname, tracePath } = document.body.dataset;
    const statusEl = document.getElementById('status');
    const openBtn = document.getElementById('open-btn');
    let win = null;
    let pingTimer = null;

    function launchPerfetto() {
      if (pingTimer) {
        clearInterval(pingTimer);
        pingTimer = null;
      }
      win = window.open(uiUrl, '_blank');
      if (!win) {
        statusEl.textContent = 'Browser blocked automatic popup. Click below to open the trace in Perfetto UI:';
        return;
      }
      statusEl.textContent = 'Waiting for Perfetto UI to initialize...';
      pingTimer = setInterval(() => {
        if (!win || win.closed) {
          clearInterval(pingTimer);
          pingTimer = null;
          return;
        }
        win.postMessage('PING', uiOrigin);
      }, 100);
    }

    window.addEventListener('message', async (e) => {
      if (e.source !== win || e.origin !== uiOrigin || e.data !== 'PONG') {
        return;
      }
      if (pingTimer) {
        clearInterval(pingTimer);
        pingTimer = null;
      }
      statusEl.textContent = 'Sending trace to Perfetto UI...';
      try {
        const resp = await fetch(tracePath);
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        const buffer = await resp.arrayBuffer();
        win.postMessage({
          perfetto: {
            buffer,
            title: fname,
            fileName: fname,
          },
        }, uiOrigin, [buffer]);
        statusEl.textContent = 'Trace sent to Perfetto UI.';
        openBtn.textContent = 'Open in Perfetto UI again';
      } catch (err) {
        statusEl.textContent = 'Failed to send trace: ' + err;
      }
    });

    openBtn.addEventListener('click', launchPerfetto);
    launchPerfetto();
  </script>
</body>
</html>
`

func newPerfettoTraceHandler(fileName string, data []byte) http.Handler {
	uiOrigin := strings.TrimRight(PerfettoUIURL, "/")
	uiURL := uiOrigin + "/#!/?referrer=gomlx"
	tracePath := "/" + url.PathEscape(fileName)

	r := strings.NewReplacer(
		"{{UI_URL}}", html.EscapeString(uiURL),
		"{{UI_ORIGIN}}", html.EscapeString(uiOrigin),
		"{{FNAME}}", html.EscapeString(fileName),
		"{{TRACE_PATH}}", html.EscapeString(tracePath),
		"{{SIZE_BYTES}}", strconv.Itoa(len(data)),
	)
	launcherHTML := []byte(r.Replace(perfettoLauncherHTML))

	expectedPath := "/" + fileName
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/":
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("Content-Length", strconv.Itoa(len(launcherHTML)))
			_, _ = w.Write(launcherHTML)
		case expectedPath:
			w.Header().Set("Access-Control-Allow-Origin", uiOrigin)
			w.Header().Set("Access-Control-Allow-Private-Network", "true")
			w.Header().Set("Access-Control-Allow-Methods", "GET, OPTIONS")
			w.Header().Set("Access-Control-Allow-Headers", "*")
			w.Header().Set("Cache-Control", "no-cache")
			if req.Method == http.MethodOptions {
				w.WriteHeader(http.StatusNoContent)
				return
			}
			w.Header().Set("Content-Type", "application/octet-stream")
			w.Header().Set("Content-Length", strconv.Itoa(len(data)))
			_, _ = w.Write(data)
		default:
			http.NotFound(w, req)
		}
	})
}

// serveTraceForPerfetto serves tracePath over localhost using only Go's standard library
// (zero external dependencies). It serves a self-contained launcher page that transfers the
// trace to ui.perfetto.dev via Perfetto's official postMessage PING/PONG API (avoiding browser
// CORS, CSP, and Private Network Access blocks), and also binds to 127.0.0.1:9001 when available
// with CORS + Private Network Access headers for direct ?url= fetching.
func serveTraceForPerfetto(tracePath string) error {
	data, err := os.ReadFile(tracePath)
	if err != nil {
		return errors.Wrapf(err, "failed to read trace file %q for serving", tracePath)
	}
	fileName := filepath.Base(tracePath)

	// Prefer port 9001 (the port permitted by Perfetto UI's CSP), falling back to an ephemeral port.
	ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", PerfettoDefaultPort))
	if err != nil {
		ln, err = net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			return errors.Wrap(err, "failed to listen on 127.0.0.1 for Perfetto trace server")
		}
	}

	addr := ln.Addr().String()
	_, port, _ := net.SplitHostPort(addr)
	launcherURL := fmt.Sprintf("http://%s/", addr)
	fmt.Printf("\n[GoMLX Profile] Serving %s for Perfetto UI (press Ctrl+C to stop):\n", fileName)
	fmt.Printf("  Open in browser: %s\n", launcherURL)
	fmt.Printf("  (If running over SSH, forward port %s first: ssh -L %s:127.0.0.1:%s <host>)\n\n", port, port, port)

	srv := &http.Server{Handler: newPerfettoTraceHandler(fileName, data)}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		_ = srv.Close()
	}()
	if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return errors.Wrap(err, "Perfetto trace HTTP server error")
	}
	return nil
}
