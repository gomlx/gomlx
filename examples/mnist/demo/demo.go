// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

/*
 *	Copyright 2025 Rener Castro
 *
 *	Licensed under the Apache License, Version 2.0 (the "License");
 *	you may not use this file except in compliance with the License.
 *	You may obtain a copy of the License at
 *
 *	http://www.apache.org/licenses/LICENSE-2.0
 *
 *	Unless required by applicable law or agreed to in writing, software
 *	distributed under the License is distributed on an "AS IS" BASIS,
 *	WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *	See the License for the specific language governing permissions and
 *	limitations under the License.
 */

// demo for mnist library
//
//  1. With `demo --download`: it will simply download and unpack dataset.
//  2. With `demo --train`: trains a CNN (convolutional neural network) model for "MNIST".
package main

import (
	"flag"

	"k8s.io/klog/v2"

	_ "github.com/gomlx/gomlx/backends/default"
	"github.com/gomlx/gomlx/examples/mnist"
	"github.com/gomlx/gomlx/ui/commandline"
)

// Example usage: go run demo.go -train -checkpoint=cnn_triplet_hard_01 -set="model=cnn;loss=triplet;triplet_loss_mining_strategy=hard;triplet_loss_margin=0.1"

var (
	flagTrain      = flag.Bool("train", true, "Flag to train")
	flagDownload   = flag.Bool("download", false, "Flag to download")
	flagDataDir    = flag.String("data", "~/work/mnist", "Directory to cache downloaded dataset.")
	flagCheckpoint = flag.String("checkpoint", "",
		"Checkpoint directory from/to where to load/save the trained model. Path is relative to --data.")
	flagReport = flag.Bool("report", true, "Flag to report evaluation on the validation and training datasets at the end.")
)

func main() {
	store := mnist.CreateStore()
	settings := commandline.CreateSettingsFlag(store, "")
	profFlags := commandline.CreateProfileFlags()
	klog.InitFlags(nil)
	flag.Parse()
	paramsSet, err := commandline.ParseSettings(store, *settings)
	if err != nil {
		klog.Fatal(err)
	}
	if err := profFlags.ApplyToStore(store); err != nil {
		klog.Fatal(err)
	}
	if *flagDownload {
		if err := mnist.Download(*flagDataDir); err != nil {
			klog.Fatal(err)
		}
		klog.Infof("Data downloaded in %s", *flagDataDir)
	}
	if *flagTrain {
		if err := mnist.Train(store, *flagDataDir, *flagCheckpoint, *flagReport, paramsSet); err != nil {
			klog.Fatal(err)
		}
	}
	if !*flagDownload && !*flagTrain {
		klog.Info("exit: usage -download and/or -train, optional -data")
	}
}
