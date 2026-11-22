package neuralnet

import (
	"math"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
)

// ---------------------------------------------------------
// Activation Function Tests
// ---------------------------------------------------------

func TestActivationFunctions(t *testing.T) {
	assert.InDelta(t, 0.5, SigmoidFunc(0), 0.001)
	assert.Equal(t, 0.0, ReLUFunc(-2))
	assert.Equal(t, 2.0, ReLUFunc(2))
	assert.InDelta(t, math.Tanh(1.0), TanhFunc(1.0), 0.0001)
	assert.Equal(t, 5.0, LinearFunc(5.0))
}

// ---------------------------------------------------------
// Weight Initialization
// ---------------------------------------------------------

func TestInitWeightsShape(t *testing.T) {
	n := NewNetworkWithSeed(3, nil, 4, []string{Linear}, 0.01, LossMSE, OptimizerSGD, 1)
	assert.Len(t, n.Weights[0], 4)
	assert.Len(t, n.Weights[0][0], 3)
}

// ---------------------------------------------------------
// Loss Function Tests
// ---------------------------------------------------------

func TestMSELoss(t *testing.T) {
	p := []float64{0.1, 0.9}
	tg := []float64{0, 1}
	l := mseLoss(p, tg)
	assert.True(t, l > 0)
}

func TestCrossEntropyLoss(t *testing.T) {
	p := []float64{0.2}
	tg := []float64{1.0}
	l := binaryCrossEntropyLoss(p, tg)
	assert.InDelta(t, -math.Log(0.2), l, 1e-12)
}

// Multi-label sigmoid output must penalise false positives too (old code only counted target=1 terms).
func TestBinaryCrossEntropyMultiOutput(t *testing.T) {
	l := binaryCrossEntropyLoss([]float64{0.9, 0.9}, []float64{1, 0})
	assert.InDelta(t, -math.Log(0.9)-math.Log(0.1), l, 1e-12)
}

func TestCrossEntropyLossMulticlass(t *testing.T) {
	p := []float64{0.1, 0.8, 0.1}
	tg := []float64{0, 1, 0}
	l := crossEntropyLoss(p, tg)
	assert.InDelta(t, -math.Log(0.8), l, 1e-12)
}

// ---------------------------------------------------------
// Softmax Test
// ---------------------------------------------------------

func TestSoftmax(t *testing.T) {
	z := []float64{1.0, 2.0, 3.0}
	s := softmax(z)

	sum := 0.0
	for _, v := range s {
		sum += v
	}

	assert.InDelta(t, 1.0, sum, 1e-6)
	assert.True(t, s[2] > s[1] && s[1] > s[0])
}

// ---------------------------------------------------------
// Network Creation
// ---------------------------------------------------------

func TestNewNetwork(t *testing.T) {
	n := NewNetwork(
		4,
		[]int{5},
		3,
		[]string{ReLU, Softmax},
		0.01,
		LossCrossEntropy,
		OptimizerSGD,
	)

	assert.Equal(t, 4, n.InputSize)
	assert.Equal(t, 3, n.OutputSize)
	assert.Len(t, n.Weights, 2)
	assert.True(t, n.IsSoftmaxOut)
}

func TestNewNetworkFromConfig(t *testing.T) {
	n := NewNetworkFromConfig(NetworkConfig{
		InputSize:    4,
		HiddenSizes:  []int{5},
		OutputSize:   3,
		Activations:  []string{ReLU, Softmax},
		LearningRate: 0.01,
		Loss:         LossCrossEntropy,
		Optimizer:    OptimizerAdam,
		UseSeed:      true,
		Seed:         42,
		L2:           0.001,
		MaxGradNorm:  1,
		MaxGradValue: 0.5,
		DropoutRates: []float64{0.2},
	})

	assert.Equal(t, []string{ReLU, Softmax}, n.ActivationNames)
	assert.Equal(t, int64(42), n.Seed)
	assert.True(t, n.UseSeed)
	assert.Equal(t, 0.001, n.L2)
	assert.Equal(t, 1.0, n.MaxGradNorm)
	assert.Equal(t, 0.5, n.MaxGradValue)
	assert.Equal(t, []float64{0.2, 0}, n.DropoutRates)
}

func TestNewNetworkWithSeedIsRepeatable(t *testing.T) {
	n1 := NewNetworkWithSeed(
		2,
		[]int{3},
		1,
		[]string{Tanh, Sigmoid},
		0.01,
		LossMSE,
		OptimizerSGD,
		7,
	)
	n2 := NewNetworkWithSeed(
		2,
		[]int{3},
		1,
		[]string{Tanh, Sigmoid},
		0.01,
		LossMSE,
		OptimizerSGD,
		7,
	)

	assert.Equal(t, n1.Weights, n2.Weights)
	assert.Equal(t, n1.Biases, n2.Biases)
}

func TestNewNetworkRejectsInvalidOptimizer(t *testing.T) {
	assert.Panics(t, func() {
		NewNetwork(
			2,
			[]int{3},
			1,
			[]string{ReLU, Sigmoid},
			0.01,
			LossCrossEntropy,
			"Typo",
		)
	})
}

func TestNewNetworkRejectsHiddenSoftmax(t *testing.T) {
	assert.Panics(t, func() {
		NewNetwork(
			2,
			[]int{3},
			1,
			[]string{Softmax, Sigmoid},
			0.01,
			LossCrossEntropy,
			OptimizerSGD,
		)
	})
}

func TestNewNetworkRejectsInvalidShapeConfig(t *testing.T) {
	assert.Panics(t, func() {
		NewNetworkFromConfig(NetworkConfig{
			InputSize:    0,
			OutputSize:   1,
			Activations:  []string{Sigmoid},
			LearningRate: 0.01,
			Loss:         LossMSE,
			Optimizer:    OptimizerSGD,
		})
	})
}

func TestNewNetworkRejectsInvalidLossActivationPair(t *testing.T) {
	assert.Panics(t, func() {
		NewNetwork(
			2,
			nil,
			1,
			[]string{Linear},
			0.01,
			LossCrossEntropy,
			OptimizerSGD,
		)
	})
}

// ---------------------------------------------------------
// Forward Pass
// ---------------------------------------------------------

func TestPredictShape(t *testing.T) {
	n := NewNetwork(
		3,
		[]int{4},
		2,
		[]string{ReLU, Softmax},
		0.01,
		LossCrossEntropy,
		OptimizerSGD,
	)

	out := n.Predict([]float64{0.2, 0.1, 0.9})
	assert.Len(t, out, 2)
}

// ---------------------------------------------------------
// PredictBatch
// ---------------------------------------------------------

func TestPredictBatch(t *testing.T) {
	n := NewNetwork(
		2,
		[]int{4},
		1,
		[]string{ReLU, Sigmoid},
		0.01,
		LossMSE,
		OptimizerSGD,
	)

	inputs := [][]float64{
		{0, 0},
		{1, 1},
		{0, 1},
	}

	outs := n.PredictBatch(inputs)
	assert.Len(t, outs, 3)
	assert.Len(t, outs[0], 1)
}

// ---------------------------------------------------------
// Save & Load
// ---------------------------------------------------------

func TestSaveLoad(t *testing.T) {
	n1 := NewNetwork(
		3,
		[]int{4},
		1,
		[]string{Tanh, Sigmoid},
		0.05,
		LossMSE,
		OptimizerSGD,
	)

	filename := "test_weights.json"
	err := n1.SaveWeights(filename)
	assert.NoError(t, err)
	defer os.Remove(filename)

	n2 := NewNetwork(
		3,
		[]int{4},
		1,
		[]string{Tanh, Sigmoid},
		0.05,
		LossMSE,
		OptimizerSGD,
	)

	err = n2.LoadWeights(filename)
	assert.NoError(t, err)

	assert.Equal(t, n1.Weights, n2.Weights)
	assert.Equal(t, n1.Biases, n2.Biases)
}

func TestLoadWeightsRejectsHiddenSizeMismatch(t *testing.T) {
	n1 := NewNetwork(
		3,
		[]int{4},
		1,
		[]string{Tanh, Sigmoid},
		0.05,
		LossMSE,
		OptimizerSGD,
	)

	filename := "test_weights_mismatch.json"
	err := n1.SaveWeights(filename)
	assert.NoError(t, err)
	defer os.Remove(filename)

	n2 := NewNetwork(
		3,
		[]int{5},
		1,
		[]string{Tanh, Sigmoid},
		0.05,
		LossMSE,
		OptimizerSGD,
	)

	err = n2.LoadWeights(filename)
	assert.Error(t, err)
}

func TestSaveLoadPreservesMetadata(t *testing.T) {
	n1 := NewNetworkFromConfig(NetworkConfig{
		InputSize:    3,
		HiddenSizes:  []int{4},
		OutputSize:   1,
		Activations:  []string{Tanh, Sigmoid},
		LearningRate: 0.05,
		Loss:         LossCrossEntropy,
		Optimizer:    OptimizerAdam,
		UseSeed:      true,
		Seed:         9,
		L2:           0.01,
		MaxGradNorm:  2,
		MaxGradValue: 0.75,
		DropoutRates: []float64{0.1},
	})

	filename := "test_weights_metadata.json"
	err := n1.SaveWeights(filename)
	assert.NoError(t, err)
	defer os.Remove(filename)

	n2 := NewNetworkFromConfig(NetworkConfig{
		InputSize:    3,
		HiddenSizes:  []int{4},
		OutputSize:   1,
		Activations:  []string{Tanh, Sigmoid},
		LearningRate: 0.01,
		Loss:         LossCrossEntropy,
		Optimizer:    OptimizerAdam,
	})

	err = n2.LoadWeights(filename)
	assert.NoError(t, err)
	assert.Equal(t, n1.Weights, n2.Weights)
	assert.Equal(t, n1.Biases, n2.Biases)
	assert.Equal(t, n1.L2, n2.L2)
	assert.Equal(t, n1.MaxGradNorm, n2.MaxGradNorm)
	assert.Equal(t, n1.MaxGradValue, n2.MaxGradValue)
	assert.Equal(t, n1.DropoutRates, n2.DropoutRates)
}

// ---------------------------------------------------------
// Simple Training - XOR (SGD)
// ---------------------------------------------------------

func TestTrainXOR_SGD(t *testing.T) {
	inputs := [][]float64{
		{0, 0},
		{0, 1},
		{1, 0},
		{1, 1},
	}
	targets := [][]float64{
		{0},
		{1},
		{1},
		{0},
	}

	n := NewNetwork(
		2,
		[]int{8},
		1,
		[]string{Tanh, Sigmoid},
		0.1,
		LossMSE,
		OptimizerSGD,
	)

	for epoch := 0; epoch < 6000; epoch++ {
		n.TrainBatch(inputs, targets)
	}

	for i := range inputs {
		out := n.Predict(inputs[i])[0]
		assert.InDelta(t, targets[i][0], out, 0.35)
	}
}

// ---------------------------------------------------------
// XOR - Adam Optimizer
// ---------------------------------------------------------

func TestTrainXOR_Adam(t *testing.T) {
	inputs := [][]float64{
		{0, 0},
		{0, 1},
		{1, 0},
		{1, 1},
	}
	targets := [][]float64{
		{0},
		{1},
		{1},
		{0},
	}

	n := NewNetwork(
		2,
		[]int{8},
		1,
		[]string{Tanh, Sigmoid},
		0.01,
		LossMSE,
		OptimizerAdam,
	)

	for epoch := 0; epoch < 2000; epoch++ {
		n.TrainBatch(inputs, targets)
	}

	for i := range inputs {
		out := n.Predict(inputs[i])[0]
		assert.InDelta(t, targets[i][0], out, 0.35)
	}
}

func TestSigmoidCrossEntropyUsesLogitGradient(t *testing.T) {
	n := NewNetwork(
		1,
		nil,
		1,
		[]string{Sigmoid},
		0.1,
		LossCrossEntropy,
		OptimizerSGD,
	)
	n.Weights = [][][]float64{{{0}}}
	n.Biases = [][]float64{{0}}

	n.Train([]float64{1}, []float64{1})

	assert.InDelta(t, 0.05, n.Weights[0][0][0], 1e-12)
	assert.InDelta(t, 0.05, n.Biases[0][0], 1e-12)
}

func TestTrainEpochAndEvaluate(t *testing.T) {
	inputs := [][]float64{
		{0, 0},
		{0, 1},
		{1, 0},
		{1, 1},
	}
	targets := [][]float64{
		{0},
		{1},
		{1},
		{0},
	}

	n := NewNetworkWithSeed(
		2,
		[]int{8},
		1,
		[]string{Tanh, Sigmoid},
		0.05,
		LossMSE,
		OptimizerAdam,
		11,
	)

	initial := n.Evaluate(inputs, targets)
	for epoch := 0; epoch < 500; epoch++ {
		n.TrainEpoch(inputs, targets, 2, true)
	}
	final := n.Evaluate(inputs, targets)

	assert.Equal(t, 4, final.Total)
	assert.True(t, final.Loss < initial.Loss)
	assert.True(t, final.Accuracy >= 0.5)
}

func TestGradientValueClipping(t *testing.T) {
	n := NewNetworkFromConfig(NetworkConfig{
		InputSize:    1,
		OutputSize:   1,
		Activations:  []string{Linear},
		LearningRate: 1,
		Loss:         LossMSE,
		Optimizer:    OptimizerSGD,
		MaxGradValue: 0.1,
	})
	n.Weights = [][][]float64{{{0}}}
	n.Biases = [][]float64{{0}}

	n.Train([]float64{10}, []float64{10})

	assert.InDelta(t, 0.1, n.Weights[0][0][0], 1e-12)
	assert.InDelta(t, 0.1, n.Biases[0][0], 1e-12)
}

func TestL2RegularizationShrinksWeights(t *testing.T) {
	n := NewNetworkFromConfig(NetworkConfig{
		InputSize:    1,
		OutputSize:   1,
		Activations:  []string{Linear},
		LearningRate: 0.1,
		Loss:         LossMSE,
		Optimizer:    OptimizerSGD,
		L2:           0.5,
	})
	n.Weights = [][][]float64{{{2}}}
	n.Biases = [][]float64{{0}}

	n.Train([]float64{0}, []float64{0})

	assert.InDelta(t, 1.9, n.Weights[0][0][0], 1e-12)
	assert.InDelta(t, 0, n.Biases[0][0], 1e-12)
}

func TestDropoutChangesTrainingGradientOnly(t *testing.T) {
	n := NewNetworkFromConfig(NetworkConfig{
		InputSize:    1,
		HiddenSizes:  []int{1},
		OutputSize:   1,
		Activations:  []string{Linear, Linear},
		LearningRate: 0.01, // small step: a kept unit must lower the output, a dropped unit leaves it unchanged

		Loss:         LossMSE,
		Optimizer:    OptimizerSGD,
		UseSeed:      true,
		Seed:         1,
		DropoutRates: []float64{0.5},
	})
	n.Weights = [][][]float64{{{1}}, {{1}}}
	n.Biases = [][]float64{{0}, {0}}

	beforePredict := n.Predict([]float64{1})[0]
	n.Train([]float64{1}, []float64{0})
	afterPredict := n.Predict([]float64{1})[0]

	assert.Equal(t, 1.0, beforePredict)
	assert.True(t, afterPredict <= beforePredict)
}

// ---------------------------------------------------------
// Softmax + CrossEntropy (Multiclass)
// ---------------------------------------------------------

func TestSoftmaxCrossEntropyTraining(t *testing.T) {
	inputs := [][]float64{
		{1, 0},
		{0, 1},
	}
	targets := [][]float64{
		{1, 0},
		{0, 1},
	}

	n := NewNetwork(
		2,
		[]int{6},
		2,
		[]string{ReLU, Softmax},
		0.1,
		LossCrossEntropy,
		OptimizerSGD,
	)

	for epoch := 0; epoch < 1500; epoch++ {
		n.TrainBatch(inputs, targets)
	}

	out1 := n.Predict([]float64{1, 0})
	out2 := n.Predict([]float64{0, 1})

	assert.True(t, out1[0] > out1[1])
	assert.True(t, out2[1] > out2[0])
}

// ---------------------------------------------------------
// Gradient check: backprop vs numerical gradient
// ---------------------------------------------------------

func TestGradientsMatchNumerical(t *testing.T) {
	cases := []struct {
		name   string
		acts   []string
		loss   string
		out    int
		target []float64
	}{
		{"tanh-linear-mse", []string{Tanh, Linear}, LossMSE, 2, []float64{0.3, -0.5}},
		{"relu-sigmoid-mse", []string{ReLU, Sigmoid}, LossMSE, 2, []float64{1, 0}},
		{"tanh-sigmoid-ce-multilabel", []string{Tanh, Sigmoid}, LossCrossEntropy, 3, []float64{1, 0, 1}},
		{"relu-softmax-ce", []string{ReLU, Softmax}, LossCrossEntropy, 3, []float64{0, 1, 0}},
		{"tanh-softmax-mse", []string{Tanh, Softmax}, LossMSE, 3, []float64{0, 1, 0}},
	}
	input := []float64{0.4, -0.7, 0.2}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			n := NewNetworkWithSeed(3, []int{4}, tc.out, tc.acts, 0.1, tc.loss, OptimizerSGD, 3)
			dW, dB := zeroMatrix3(n)
			n.accumulateGradients(input, tc.target, 0, dW, dB)

			lossAt := func() float64 { return n.LossFunc(n.Predict(input), tc.target) }
			const h = 1e-6
			for l := range n.Weights {
				for i := range n.Weights[l] {
					for j := range n.Weights[l][i] {
						orig := n.Weights[l][i][j]
						n.Weights[l][i][j] = orig + h
						up := lossAt()
						n.Weights[l][i][j] = orig - h
						down := lossAt()
						n.Weights[l][i][j] = orig
						assert.InDelta(t, (up-down)/(2*h), dW[l][i][j], 1e-5, "W[%d][%d][%d]", l, i, j)
					}
					orig := n.Biases[l][i]
					n.Biases[l][i] = orig + h
					up := lossAt()
					n.Biases[l][i] = orig - h
					down := lossAt()
					n.Biases[l][i] = orig
					assert.InDelta(t, (up-down)/(2*h), dB[l][i], 1e-5, "B[%d][%d]", l, i)
				}
			}
		})
	}
}

func zeroMatrix3(n *Network) ([][][]float64, [][]float64) {
	dW := make([][][]float64, len(n.Weights))
	dB := make([][]float64, len(n.Weights))
	for l := range n.Weights {
		dW[l] = zeroMatrix(len(n.Weights[l]), len(n.Weights[l][0]))
		dB[l] = make([]float64, len(n.Biases[l]))
	}
	return dW, dB
}

// ---------------------------------------------------------
// Reproducibility, validation, optimizer details
// ---------------------------------------------------------

func TestSeededTrainingWithDropoutIsReproducible(t *testing.T) {
	build := func() *Network {
		return NewNetworkFromConfig(NetworkConfig{
			InputSize: 3, HiddenSizes: []int{16}, OutputSize: 2,
			Activations: []string{ReLU, Softmax}, LearningRate: 0.01,
			Loss: LossCrossEntropy, Optimizer: OptimizerAdam,
			UseSeed: true, Seed: 5, DropoutRates: []float64{0.3},
		})
	}
	xs := [][]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}}
	ys := [][]float64{{1, 0}, {0, 1}, {0, 1}, {1, 0}, {0, 1}, {1, 0}}

	a, b := build(), build()
	for i := 0; i < 20; i++ {
		a.TrainEpoch(xs, ys, 4, true)
		b.TrainEpoch(xs, ys, 4, true)
	}
	assert.Equal(t, a.Weights, b.Weights)
	assert.Equal(t, a.Biases, b.Biases)
}

func TestPredictBatchPanicsOnBadInputInCaller(t *testing.T) {
	n := NewNetwork(2, nil, 1, []string{Sigmoid}, 0.1, LossMSE, OptimizerSGD)
	assert.Panics(t, func() { n.PredictBatch([][]float64{{1, 2}, {1}}) })
}

func TestAdamFirstStepMagnitude(t *testing.T) {
	n := NewNetwork(1, nil, 1, []string{Linear}, 0.1, LossMSE, OptimizerAdam)
	n.Weights = [][][]float64{{{0}}}
	n.Biases = [][]float64{{0}}
	n.Train([]float64{1}, []float64{1}) // gradient < 0 -> weight moves up by ~lr after bias correction
	assert.InDelta(t, 0.1, n.Weights[0][0][0], 1e-6)
}

func TestTrainEpochLossIsWeightedByBatchSize(t *testing.T) {
	n := NewNetwork(1, nil, 1, []string{Linear}, 1e-9, LossMSE, OptimizerSGD)
	n.Weights = [][][]float64{{{0}}}
	n.Biases = [][]float64{{0}}
	// Batch of 2 has mean loss 1, last batch of 1 has loss 4 -> mean over samples is 2, not 2.5.
	xs := [][]float64{{0}, {0}, {0}}
	ys := [][]float64{{1}, {1}, {2}}
	assert.InDelta(t, 2.0, n.TrainEpoch(xs, ys, 2, false), 1e-6)
}

func TestLoadWeightsResetsAdamState(t *testing.T) {
	n := NewNetwork(2, []int{3}, 1, []string{Tanh, Sigmoid}, 0.01, LossMSE, OptimizerAdam)
	n.Train([]float64{1, 0}, []float64{1})
	assert.Equal(t, 1, n.T)

	filename := "test_weights_adam_reset.json"
	assert.NoError(t, n.SaveWeights(filename))
	defer os.Remove(filename)
	assert.NoError(t, n.LoadWeights(filename))
	assert.Equal(t, 0, n.T)
	assert.Equal(t, 0.0, n.MW[0][0][0])
}
