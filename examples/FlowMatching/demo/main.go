// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"flag"
	"fmt"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/support"
	"github.com/gomlx/compute/support/humanize"
	fm "github.com/gomlx/gomlx/examples/FlowMatching"
	"github.com/gomlx/gomlx/examples/oxfordflowers102/diffusion"
	"github.com/gomlx/gomlx/support/exceptions"
	"github.com/gomlx/gomlx/ui/commandline"
	"k8s.io/klog/v2"

	_ "github.com/gomlx/gomlx/backends/default"
)

var (
	flagDataDir           = flag.String("data", "~/work/oxfordflowers102", "Directory to cache downloaded and generated dataset files.")
	flagEval              = flag.Bool("eval", true, "Whether to evaluate the model on the validation data in the end.")
	flagVerbosity         = flag.Int("verbosity", 1, "Level of verbosity, the higher the more verbose.")
	flagCheckpoint        = flag.String("checkpoint", "", "Directory save and load checkpoints from. If left empty, no checkpoints are created.")
)

var (
	backend = compute.MustNew()
)

func main() {
	store := fm.CreateStore()
	settings := commandline.CreateSettingsFlag(store, "")
	profFlags := commandline.CreateProfileFlags()
	klog.InitFlags(nil)
	flag.Parse()
	paramsSet := check1(commandline.ParseSettings(store, *settings))
	check(profFlags.ApplyToStore(store))
	if *flagVerbosity >= 1 {
		fmt.Printf("Backend: %s\n\t%s\n", backend.Name(), backend.Description())
		fmt.Println(commandline.SprintSettings(store))
	}
	config := diffusion.NewConfig(backend, store, *flagDataDir, paramsSet)
	err := exceptions.TryCatch[error](func() {
		fm.TrainModel(config, *flagCheckpoint, *flagEval, *flagVerbosity)
	})
	if err != nil {
		klog.Fatalf("Failed with error: %+v", err)
	}
	fmt.Printf("MaxRSS: %s\n", humanize.Bytes(support.MaxRSS()))
}

// check reports and exits on error.
func check(err error) {
	if err == nil {
		return
	}
	klog.Fatalf("Fatal error: %+v", err)
}

// check1 reports and exits on error. Otherwise returns the value passed.
func check1[T any](v T, err error) T {
	check(err)
	return v
}
