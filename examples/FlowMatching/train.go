// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fm

import (
	"fmt"
	"path"
	"strings"
	"time"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support"
	"github.com/gomlx/compute/support/humanize"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	flowers "github.com/gomlx/gomlx/examples/oxfordflowers102"
	"github.com/gomlx/gomlx/examples/oxfordflowers102/diffusion"
	"github.com/gomlx/gomlx/ml/layers/norm"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/checkpoint"
	"github.com/gomlx/gomlx/ml/train"
	"github.com/gomlx/gomlx/ml/train/loss"
	"github.com/gomlx/gomlx/ml/train/metric"
	"github.com/gomlx/gomlx/ml/train/optimizer"
	"github.com/gomlx/gomlx/ml/train/optimizer/cosineschedule"
	"github.com/gomlx/gomlx/ui/commandline"
	"github.com/gomlx/gomlx/ui/gonb/plotly"
	stdplots "github.com/gomlx/gomlx/ui/plot"
	"k8s.io/klog/v2"
)

// TrainModel with a given config -- it includes the scope with hyperparameters.
func TrainModel(config *diffusion.Config, checkpointPath string, evaluateOnEnd bool, verbosity int) {
	store := config.Store
	scope := store.RootScope()
	paramsSet := config.ParamsSet
	backend := config.Backend

	// Backend handles creation of ML computation graphs, accelerator resources, etc.
	if verbosity >= 1 {
		fmt.Printf("Backend %q:\t%s\n", backend.Name(), backend.Description())
	}

	// Checkpoints saving.
	checkpointHandler, samplesNoise, samplesFlowerIds := config.AttachCheckpoint(checkpointPath)
	_ = samplesFlowerIds
	if samplesNoise == nil {
		klog.Exitf("A checkpoint directory name with --checkpoint is required for storing evolution of some samples, none given")
	}
	if verbosity >= 2 {
		fmt.Println(commandline.SprintSettings(store))
	}
	if model.GetParamOr(scope, "rng_reset", true) {
		// Reset RNG with some pseudo-random value.
		_ = store.ResetRNGState()
	}
	if verbosity >= 1 {
		// Enumerate parameters that were set.
		for _, paramsPath := range paramsSet {
			pScope, name := path.Split(paramsPath)
			if pScope != "" && len(pScope) > 1 && strings.HasSuffix(pScope, "/") {
				pScope = pScope[:len(pScope)-1]
			}
			if pScope == "" {
				if value, found := scope.GetParam(name); found {
					fmt.Printf("\t%s=%v\n", name, value)
				}
			} else {
				if value, found := store.Scope(pScope).GetParam(name); found {
					fmt.Printf("\tscope=%q %s=%v\n", pScope, name, value)
				}
			}
		}
	}

	// Create datasets used for training and evaluation.
	trainInMemoryDS, validationDS := config.CreateInMemoryDatasets()
	trainEvalDS := trainInMemoryDS.Copy()
	trainInMemoryDS.Shuffle().Infinite(true).BatchSize(config.BatchSize, true)
	trainEvalDS.BatchSize(config.EvalBatchSize, false)
	validationDS.BatchSize(config.EvalBatchSize, false)
	var trainDS train.Dataset
	if model.GetParamOr(scope, "diffusion_balanced_dataset", false) {
		fmt.Println("\t - Using balanced datasets.")
		balancedTrainDS := check1(flowers.NewBalancedDataset(config.Backend, config.DataDir, config.ImageSize))
		trainDS = balancedTrainDS
	} else {
		trainDS = trainInMemoryDS
	}

	// Custom loss: model returns scalar loss as the second element of the predictions.
	customLoss := func(labels, predictions []*Node) *Node { return predictions[1] }

	// Create a train.Trainer: this object will orchestrate running the model, feeding
	// results to the optimizer, evaluating the metrics, etc. (all happens in trainer.TrainStep)
	trainer := train.NewTrainer(backend, store, BuildTrainComputation(config), customLoss,
		optimizer.FromStore(store),
		[]metric.Interface{}, // trainMetrics
		[]metric.Interface{}) // evalMetrics
	if config.NanLogger != nil {
		trainer.OnExecCreation(func(exec *model.Exec, _ train.GraphType) {
			config.NanLogger.AttachToExec(exec)
		})
	}

	// Use a standard training loop.
	loop := train.NewLoop(trainer)
	if verbosity >= 0 {
		commandline.AttachProgressBar(loop)
	}
	check(commandline.AttachDefaultProfiler(loop, backend))

	// Checkpoint saving: every 3 minutes of training.
	if checkpointHandler != nil {
		period := check1(
			time.ParseDuration(model.GetParamOr(scope, "checkpoint_frequency", "3m")))
		train.PeriodicCallback(loop, period, true, "saving checkpoint", 100,
			func(loop *train.Loop, metrics []*tensors.Tensor) error {
				return checkpointHandler.Save()
			})
	}

	// Attach Plotly plots: plot points at exponential steps.
	// The points generated are saved along the checkpoint directory (if one is given).
	var plotter *plotly.PlotConfig
	if model.GetParamOr(scope, plotly.ParamPlots, false) {
		plotter = plotly.New().
			WithCheckpoint(checkpointHandler).
			Dynamic().
			WithDatasets(trainEvalDS, validationDS).
			WithBatchNormalizationAveragesUpdate(trainEvalDS)
	}
	_ = plotter

	// Generate samples from fixed noise to monitor the training.
	generator := NewImagesGenerator(config, samplesNoise, samplesFlowerIds, 20)
	// KID is a InceptionV3 based pretrained model only used to measured similarity of the
	// images between generated flowers and the original. It's a metric.
	var kid *KidGenerator
	if model.GetParamOr(scope, "kid", false) {
		kidDS := validationDS.Copy()
		kidDS.Shuffle().BatchSize(config.EvalBatchSize, true)
		kid = NewKidGenerator(config, kidDS, 5)
	}

	samplesFrequency := model.GetParamOr(scope, "samples_during_training_frequency", 200)
	samplesFrequencyGrowth := model.GetParamOr(scope, "samples_during_training_frequency_growth", 1.2)
	if plotter != nil {
		train.ExponentialCallback(loop, samplesFrequency, samplesFrequencyGrowth, true,
			"Monitor", 0, func(loop *train.Loop, metrics []*tensors.Tensor) error {
				return TrainingMonitor(checkpointHandler, loop, metrics, plotter, plotter.EvalDatasets, generator, kid)
			})
	}

	// Loop for given number of steps.
	numTrainSteps := model.GetParamOr(scope, "train_steps", 0)
	globalStep := int(optimizer.GetGlobalStep(scope.Store()))
	if globalStep < numTrainSteps {
		fmt.Println("Starting training stage:")
		var startCPUTime time.Duration
		var startWallTime time.Time
		loop.OnFirstStep("cpu_and_wall_time_tracker", 1000, func(loop *train.Loop, _ []*tensors.Tensor) error {
			// Skip the first step (when most of the time goes on compiling the graph).
			startCPUTime = support.CPUTime()
			startWallTime = time.Now()
			return nil
		})
		_, err := loop.RunSteps(trainDS, numTrainSteps-globalStep)
		if verbosity >= 1 {
			fmt.Printf("\t[Step %d] median train step: %s\n",
				loop.LoopStep, humanize.Duration(loop.MedianTrainStepDuration()))
			if timedSteps := loop.LoopStep - loop.StartStep - 1; timedSteps > 0 {
				totalCPUTime := support.CPUTime() - startCPUTime
				totalWallTime := time.Since(startWallTime)
				fmt.Printf("\tCPU Time/step: %s\n",
					humanize.Duration(totalCPUTime/time.Duration(timedSteps)))
				if totalCPUTime > 0 && totalWallTime > 0 {
					fmt.Printf("\tMean core utilization: %.1f\n",
						float64(totalCPUTime)/float64(totalWallTime))
				}
			}
		}
		if err != nil {
			if loop.LoopStep > loop.StartStep {
				klog.Infof("Debug checkpoint save before crashing at loop step %d", loop.LoopStep)
				errSave := checkpointHandler.Save()
				if errSave != nil {
					klog.Errorf("Error while saving checkpoint before crashing: %+v", errSave)
				}
			}
			klog.Fatalf("Error during training: %+v", err)
		}

		// Update batch normalization averages, if they are used.
		bnUpdated, err := norm.UpdateBatchNormAverages(trainer, trainEvalDS)
		if err != nil {
			klog.Exitf("Error while updating batch normalization averages: %+v", err)
		}
		if bnUpdated {
			fmt.Println("\tUpdated batch normalization mean/variances averages.")
			if checkpointHandler != nil {
				check(checkpointHandler.Save())
			}
		}

	} else {
		fmt.Printf("\t - target train_steps=%d already reached. To train further, set a number additional "+
			"to current global step.\n", numTrainSteps)
	}

	// Finally, print an evaluation on train and test datasets.
	if evaluateOnEnd {
		if verbosity >= 1 {
			fmt.Println()
		}
		check(commandline.ReportEval(trainer, trainEvalDS, validationDS))
	}
}

// BuildTrainComputation builds the ModelFn for training and evaluation.
//
// It generates the random noise as the "source distribution" for each example image,
// as well as random values of t -> [0,1), used to train.
func BuildTrainComputation(config *diffusion.Config) train.ModelFn {
	return func(scope *model.Scope, spec any, inputs []*Node) []*Node {
		g := inputs[0].Graph()

		// Prepare the input image and noise.
		images := inputs[0]
		if _, ok := spec.(*flowers.BalancedDataset); ok {
			// For BalancedDataset we need to gather the images from the examples.
			examplesIdx := inputs[1]
			images = Gather(images, InsertAxes(examplesIdx, -1), false)
		}
		flowerIds := inputs[2]
		batchSize := images.Shape().Dimensions[0]
		dtype := config.DType

		// Augment images, if not training.
		images = diffusion.AugmentImages(scope, images)

		// Convert to the corresponding image size.
		config.NanLogger.TraceFirstNaN(images, "RawImages")
		images = config.PreprocessImages(images, true)
		config.NanLogger.TraceFirstNaN(images, "NormalizedImages")
		images = ConvertDType(images, dtype)

		// Gaussian noise to be transposed to the images.
		noises := scope.RandomNormal(g, images.Shape())
		config.NanLogger.TraceFirstNaN(noises, "noises")

		// Cosine schedule, if enabled.
		cosineschedule.New(scope, g, dtype).FromScope().Done()

		// Sample noise at different schedules.
		t := scope.RandomUniform(g, shapes.Make(dtype, batchSize, 1, 1, 1))
		if scope.IsTraining(g) {
			// During training, we bias towards the end (larger times t), since it's more detailed shifts.
			t = Sqrt(t)
		} else {
			// During evaluation, we only look for t >= 0.5: for smaller values probably it is going to
			// be pretty random, and the loss gets washed away.
			t = DivScalar(OnePlus(t), 2)
		}
		noisyImages := Add(
			Mul(images, t),
			Mul(noises, OneMinus(t)))
		config.NanLogger.TraceFirstNaN(noisyImages, "noisyImages (A)")
		noisyImages = StopGradient(noisyImages)

		// Target and predicted velocity (aka. u(X,t)).
		targetVelocity := Sub(images, noises)
		predictedVelocity := diffusion.UNetModelGraph(scope, config.NanLogger, noisyImages, t, flowerIds)
		config.NanLogger.TraceFirstNaN(predictedVelocity, "predictedVelocity")

		// Calculate our loss inside the model: use losses.ParamLoss to define the loss, and if not set,
		// back-off to "diffusion_loss" hyper-param (for backward compatibility).
		// Defaults to "mae" (mean-absolute-error).
		lossName := model.GetParamOr(scope, loss.ParamLoss,
			model.GetParamOr(scope, "diffusion_loss", "mse"))
		scope.SetParam("loss", lossName) // Needed for old models that used "diffusion_loss".
		lossFn := check1(loss.LossFromScope(scope))

		// Large reduce operations lead to overflow for low-precision dtypes. We up-convert in those cases, before calculating the loss.
		if dtype == dtypes.Float16 || dtype == dtypes.BFloat16 {
			targetVelocity = ConvertDType(targetVelocity, dtypes.Float32)
			predictedVelocity = ConvertDType(predictedVelocity, dtypes.Float32)
		}

		theLoss := lossFn([]*Node{targetVelocity}, []*Node{predictedVelocity})
		if !theLoss.IsScalar() {
			theLoss = ReduceAllMean(theLoss)
		}
		return []*Node{predictedVelocity, theLoss}
	}
}

// TrainingMonitor is periodically called during training, and is used to report metrics and generate sample images at
// the current training step.
func TrainingMonitor(checkpointHandler *checkpoint.Handler, loop *train.Loop, metrics []*tensors.Tensor,
	plotter stdplots.Plotter, evalDatasets []train.Dataset, generator *ImagesGenerator, kid *KidGenerator) error {
	//fmt.Printf("\n[... evaluating@%d ...] [median train step (ms): %d]\n", loop.LoopStep, loop.MedianTrainStepDuration().Milliseconds())

	// Save checkpoint, just in case.
	if checkpointHandler == nil {
		// Only works if there is a model directory.
		return nil
	}
	check(checkpointHandler.Save())
	check(checkpointHandler.Backup()) // Save backup, so these checkpoint doesn't get automatically collected.

	// Update plotter with metrics.
	check(stdplots.AddTrainAndEvalMetrics(plotter, loop, metrics, evalDatasets, evalDatasets[0]))

	// Kid generator
	if kid != nil {
		kidValue := kid.Eval()
		//fmt.Printf("\nKID=%f\n", kidValue.Value())
		plotter.AddPoint(
			stdplots.Point{
				MetricName: "Kernel Inception Distance",
				Short:      "KID",
				MetricType: "KID",
				Step:       float64(loop.LoopStep),
				Value:      shapes.ConvertTo[float64](kidValue.Value()),
			})
		plotter.DynamicSampleDone(false)
	}

	// Generate intermediary images.
	sampledImages := generator.Generate()
	imagesPath := fmt.Sprintf("%s%07d.tensor", diffusion.GeneratedSamplesPrefix, loop.LoopStep)
	imagesPath = path.Join(checkpointHandler.Dir(), imagesPath)
	check(sampledImages.Save(imagesPath))

	return nil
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
