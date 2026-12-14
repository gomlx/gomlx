// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package commandline_test

import (
	"flag"
	"iter"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/autodiff"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/train"
	"github.com/gomlx/gomlx/ml/train/loss"
	"github.com/gomlx/gomlx/ml/train/optimizer"
	"github.com/gomlx/gomlx/ui/commandline"
)

type sliceDataset struct{}

func (d *sliceDataset) Name() string { return "test_ds" }
func (d *sliceDataset) Iter() iter.Seq2[train.Batch, error] {
	return func(yield func(train.Batch, error) bool) {
		for {
			b := train.Batch{
				Inputs: []*tensors.Tensor{tensors.FromFlatDataAndDimensions(make([]float32, 8*4), 8, 4)},
				Labels: []*tensors.Tensor{tensors.FromFlatDataAndDimensions(make([]float32, 8*2), 8, 2)},
			}
			if !yield(b, nil) {
				return
			}
		}
	}
}

func TestGoMLXAnnotationsAndProfileFlags(t *testing.T) {
	// Ensure we restore global default annotations after test.
	defer graph.SetDefaultAnnotations(false)

	backend, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer backend.Finalize()

	t.Run("GraphAndAutodiffAnnotations", func(t *testing.T) {
		exec := graph.MustNewExec(backend, func(x *graph.Node) (*graph.Node, *graph.Node) {
			g := x.Graph()
			defer g.PushAnnotationScope("my_model/encoder")()
			h := graph.Mul(x, x)
			l := graph.ReduceAllSum(h)
			grads := autodiff.Gradient(l, x)
			return l, grads[0]
		}).WithAnnotations(true)

		x := tensors.FromFlatDataAndDimensions([]float32{1, 2, 3, 4}, 4)
		// Warmup (compiles annotated graph).
		for _, o := range exec.MustExec(x) {
			o.FinalizeAll()
		}

		prof := profile.New(backend).CollectOps(true).CollectTimeline(profile.TimelineOps).MaxExecutions(1)
		if err := prof.Start(); err != nil {
			t.Fatalf("prof.Start: %+v", err)
		}
		for _, o := range exec.MustExec(x) {
			o.FinalizeAll()
		}

		rep, err := prof.Stop()
		if err != nil {
			t.Fatalf("prof.Stop: %+v", err)
		}
		scopeSum := rep.Summary().GroupBy(profile.GroupByScope).String()
		if !strings.Contains(scopeSum, "my_model/encoder") {
			t.Errorf("expected forward scope my_model/encoder in summary:\n%s", scopeSum)
		}
		if !strings.Contains(scopeSum, "vjp") {
			t.Errorf("expected vjp scope in summary:\n%s", scopeSum)
		}
		srcSum := rep.Summary().GroupBy(profile.GroupBySource).String()
		if !strings.Contains(srcSum, "profile_test.go") {
			t.Errorf("expected profile_test.go source line in summary:\n%s", srcSum)
		}
	})

	t.Run("ProfileFlags_DeterministicOpsAndTrainLoop", func(t *testing.T) {
		tmpDir := t.TempDir()
		outBase := filepath.Join(tmpDir, "train_prof")

		fs := flag.NewFlagSet("test", flag.ContinueOnError)
		pf := commandline.CreateProfileFlagsOn(fs)
		if err := fs.Parse([]string{
			"-profile=ops",
			"-profile_output=" + outBase,
			"-profile_format=auto",
			"-profile_view=scopes_source",
			"-profile_warmup=1",
		}); err != nil {
			t.Fatalf("fs.Parse: %v", err)
		}

		store := model.NewStore()
		store.SetParam("train_steps", 1000)
		if err := pf.ApplyToStore(store); err != nil {
			t.Fatalf("ApplyToStore: %+v", err)
		}
		gotSteps := model.GetParamOr(store.RootScope(), "train_steps", 0)
		if gotSteps != 2 {
			t.Fatalf("expected ApplyToStore to force train_steps=2 (warmup=1 + steps=1), got %d", gotSteps)
		}

		modelFn := func(scope *model.Scope, spec any, inputs []*graph.Node) []*graph.Node {
			x := inputs[0]
			x = layers.Dense(scope.In("hidden"), x, true, 8)
			x = layers.Dense(scope.In("logits"), x, true, 2)
			return []*graph.Node{x}
		}

		trainer := train.NewTrainer(backend, store, modelFn, loss.MeanSquaredError, optimizer.StochasticGradientDescent().WithLearningRate(0.01).Done(), nil, nil)
		loop := train.NewLoop(trainer)
		if err := pf.AttachToLoop(loop, backend); err != nil {
			t.Fatalf("AttachToLoop: %+v", err)
		}

		ds := &sliceDataset{}
		if _, err := loop.RunSteps(ds, gotSteps); err != nil {
			t.Fatalf("loop.RunSteps: %+v", err)
		}

		for _, suffix := range []string{"_ops.pb.gz", "_trace.json.gz"} {
			p := outBase + suffix
			info, err := os.Stat(p)
			if err != nil || info.Size() == 0 {
				t.Errorf("expected non-empty profile output file %s (err=%v)", p, err)
			}
		}
	})

	t.Run("ProfileFlags_CPUSamplingSession", func(t *testing.T) {
		tmpDir := t.TempDir()
		outBase := filepath.Join(tmpDir, "cpu_prof")

		fs := flag.NewFlagSet("test_cpu", flag.ContinueOnError)
		pf := commandline.CreateProfileFlagsOn(fs)
		if err := fs.Parse([]string{
			"-profile=cpu",
			"-profile_output=" + outBase,
			"-profile_view=source",
			"-profile_warmup=1",
		}); err != nil {
			t.Fatalf("fs.Parse: %v", err)
		}
		if err := pf.Setup(); err != nil {
			t.Fatalf("Setup: %+v", err)
		}

		exec := graph.MustNewExec(backend, func(x *graph.Node) *graph.Node {
			defer x.Graph().PushAnnotationScope("bench/matmul")()
			return graph.Dot(x, x).General([]int{1}, nil, []int{0}, nil)
		})
		sess, err := pf.Start(backend)
		if err != nil {
			t.Fatalf("Start: %+v", err)
		}
		x := tensors.FromShape(shapes.Make(dtypes.Float32, 32, 32))
		for range 10 {
			out := exec.MustExec(x)[0]
			out.FinalizeAll()
		}
		if err := sess.Finish(); err != nil {
			t.Fatalf("Finish: %+v", err)
		}
		cpuPath := outBase + "_cpu.pb.gz"
		info, err := os.Stat(cpuPath)
		if err != nil || info.Size() == 0 {
			t.Errorf("expected non-empty CPU pprof file %s (err=%v)", cpuPath, err)
		}
	})
}
