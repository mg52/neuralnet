package neuralnet

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime"
	"sync"
)

// ------------------------------------------------------------
// Constants
// ------------------------------------------------------------

// Activation functions
const (
	Sigmoid = "Sigmoid"
	ReLU    = "ReLU"
	Linear  = "Linear"
	Tanh    = "Tanh"
	Softmax = "Softmax"
)

// Loss functions
const (
	LossMSE          = "MSE"
	LossCrossEntropy = "CrossEntropy"
)

// Optimizers
const (
	OptimizerSGD  = "SGD"
	OptimizerAdam = "Adam"
)

// ------------------------------------------------------------
// Network Definition
// ------------------------------------------------------------

type Network struct {
	InputSize        int
	HiddenSizes      []int
	OutputSize       int
	LearningRate     float64
	ActivationNames  []string
	Weights          [][][]float64
	Biases           [][]float64
	Activations      []func(float64) float64
	ActivationPrimes []func(float64) float64

	LossFunc         func(pred, target []float64) float64
	LossDerivative   func(pred, target []float64) []float64
	LossName         string
	IsSoftmaxOut     bool
	OutputActivation string

	Optimizer    string
	Seed         int64
	UseSeed      bool
	L2           float64
	MaxGradNorm  float64
	MaxGradValue float64
	DropoutRates []float64
	Beta1        float64
	Beta2        float64
	Epsilon      float64

	// Adam state
	M  [][]float64
	V  [][]float64
	MW [][][]float64
	VW [][][]float64
	T  int

	rngMu sync.Mutex
	rng   *rand.Rand
}

type NetworkParams struct {
	InputSize       int
	HiddenSizes     []int
	OutputSize      int
	LearningRate    float64
	ActivationNames []string
	Weights         [][][]float64
	Biases          [][]float64
	LossName        string
	Optimizer       string
	Seed            int64
	UseSeed         bool
	L2              float64
	MaxGradNorm     float64
	MaxGradValue    float64
	DropoutRates    []float64
}

type NetworkConfig struct {
	InputSize    int
	HiddenSizes  []int
	OutputSize   int
	Activations  []string
	LearningRate float64
	Loss         string
	Optimizer    string

	Seed    int64
	UseSeed bool

	L2           float64
	MaxGradNorm  float64
	MaxGradValue float64
	DropoutRates []float64
}

type Evaluation struct {
	Loss     float64
	Accuracy float64
	Correct  int
	Total    int
}

// ------------------------------------------------------------
// Initialization
// ------------------------------------------------------------

func NewNetwork(
	inputSize int,
	hiddenSizes []int,
	outputSize int,
	activationFunctions []string,
	learningRate float64,
	lossType string,
	optimizer string,
) *Network {
	return NewNetworkFromConfig(NetworkConfig{
		InputSize:    inputSize,
		HiddenSizes:  hiddenSizes,
		OutputSize:   outputSize,
		Activations:  activationFunctions,
		LearningRate: learningRate,
		Loss:         lossType,
		Optimizer:    optimizer,
	})
}

func NewNetworkWithSeed(
	inputSize int,
	hiddenSizes []int,
	outputSize int,
	activationFunctions []string,
	learningRate float64,
	lossType string,
	optimizer string,
	seed int64,
) *Network {
	return NewNetworkFromConfig(NetworkConfig{
		InputSize:    inputSize,
		HiddenSizes:  hiddenSizes,
		OutputSize:   outputSize,
		Activations:  activationFunctions,
		LearningRate: learningRate,
		Loss:         lossType,
		Optimizer:    optimizer,
		Seed:         seed,
		UseSeed:      true,
	})
}

func NewNetworkFromConfig(config NetworkConfig) *Network {
	validateConfig(config)

	hiddenSizes := append([]int(nil), config.HiddenSizes...)
	activationFunctions := append([]string(nil), config.Activations...)
	dropoutRates := normalizeDropoutRates(config.DropoutRates, len(hiddenSizes)+1)
	numLayers := len(hiddenSizes) + 1

	if len(activationFunctions) != numLayers {
		panic("activationFuncs must match the number of layers = len(hiddenSizes)+1")
	}
	if config.Optimizer != OptimizerSGD && config.Optimizer != OptimizerAdam {
		panic("Unsupported optimizer: " + config.Optimizer)
	}

	activationFuncs := make([]func(float64) float64, numLayers)
	activationPrimeFuncs := make([]func(float64) float64, numLayers)
	isSoftmaxOut := false

	for i, name := range activationFunctions {
		switch name {
		case ReLU:
			activationFuncs[i] = ReLUFunc
			activationPrimeFuncs[i] = ReLUPrimeFunc
		case Sigmoid:
			activationFuncs[i] = SigmoidFunc
			activationPrimeFuncs[i] = SigmoidPrimeFunc
		case Tanh:
			activationFuncs[i] = TanhFunc
			activationPrimeFuncs[i] = TanhPrimeFunc
		case Linear:
			activationFuncs[i] = LinearFunc
			activationPrimeFuncs[i] = LinearPrimeFunc
		case Softmax:
			if i != numLayers-1 {
				panic("Softmax is only supported as the output activation")
			}
			activationFuncs[i] = nil
			activationPrimeFuncs[i] = nil
			isSoftmaxOut = true
		default:
			panic("Unsupported activation function: " + name)
		}
	}

	n := &Network{
		InputSize:        config.InputSize,
		HiddenSizes:      hiddenSizes,
		OutputSize:       config.OutputSize,
		LearningRate:     config.LearningRate,
		ActivationNames:  activationFunctions,
		Activations:      activationFuncs,
		ActivationPrimes: activationPrimeFuncs,
		LossName:         config.Loss,
		IsSoftmaxOut:     isSoftmaxOut,
		OutputActivation: activationFunctions[numLayers-1],
		Optimizer:        config.Optimizer,
		Seed:             config.Seed,
		UseSeed:          config.UseSeed,
		L2:               config.L2,
		MaxGradNorm:      config.MaxGradNorm,
		MaxGradValue:     config.MaxGradValue,
		DropoutRates:     dropoutRates,
	}
	if n.UseSeed {
		n.rng = rand.New(rand.NewSource(n.Seed))
	} else {
		n.rng = rand.New(rand.NewSource(rand.Int63()))
	}

	// Select loss
	switch config.Loss {
	case LossMSE:
		n.LossFunc = mseLoss
		n.LossDerivative = mseLossDeriv
	case LossCrossEntropy:
		// Softmax -> categorical CE; Sigmoid -> per-output binary CE (validateConfig rejects the rest).
		n.LossFunc = crossEntropyLoss
		if !isSoftmaxOut {
			n.LossFunc = binaryCrossEntropyLoss
		}
		n.LossDerivative = crossEntropyLossDeriv
	default:
		panic("Unsupported loss type: " + config.Loss)
	}

	// Layer sizes
	layerSizes := append([]int{config.InputSize}, hiddenSizes...)
	layerSizes = append(layerSizes, config.OutputSize)

	// Allocate weights and biases
	n.Weights = make([][][]float64, numLayers)
	n.Biases = make([][]float64, numLayers)

	for i := 0; i < numLayers; i++ {
		n.Weights[i] = n.initWeights(layerSizes[i+1], layerSizes[i], activationFunctions[i])
		n.Biases[i] = n.randomArray(layerSizes[i+1])
	}

	if config.Optimizer == OptimizerAdam {
		n.Beta1, n.Beta2, n.Epsilon = 0.9, 0.999, 1e-8
		n.resetAdam()
	}

	return n
}

// resetAdam zeroes the Adam moments and step counter.
func (n *Network) resetAdam() {
	numLayers := len(n.Weights)
	n.T = 0
	n.MW = make([][][]float64, numLayers)
	n.VW = make([][][]float64, numLayers)
	n.M = make([][]float64, numLayers)
	n.V = make([][]float64, numLayers)
	for l := 0; l < numLayers; l++ {
		n.MW[l] = zeroMatrix(len(n.Weights[l]), len(n.Weights[l][0]))
		n.VW[l] = zeroMatrix(len(n.Weights[l]), len(n.Weights[l][0]))
		n.M[l] = make([]float64, len(n.Biases[l]))
		n.V[l] = make([]float64, len(n.Biases[l]))
	}
}

// ------------------------------------------------------------
// Forward Pass
// ------------------------------------------------------------

func (n *Network) Predict(input []float64) []float64 {
	// Defensive check (avoids mysterious panics)
	if len(input) != n.InputSize {
		panic(fmt.Sprintf("Predict: input length %d != InputSize %d", len(input), n.InputSize))
	}

	a := input
	for i := 0; i < len(n.Weights); i++ {
		z := computeLayerInput(a, n.Weights[i], n.Biases[i])
		if n.IsSoftmaxOut && i == len(n.Weights)-1 {
			a = softmax(z)
		} else {
			a = applyActivation(z, n.Activations[i])
		}
	}
	return a
}

// PredictBatch runs inference in parallel (good for test/eval ranking, etc.)
func (n *Network) PredictBatch(inputs [][]float64) [][]float64 {
	out := make([][]float64, len(inputs))
	if len(inputs) == 0 {
		return out
	}

	// Validate up front: a panic inside a worker goroutine cannot be recovered by the caller.
	for i := range inputs {
		if len(inputs[i]) != n.InputSize {
			panic(fmt.Sprintf("PredictBatch: input[%d] length %d != InputSize %d", i, len(inputs[i]), n.InputSize))
		}
	}

	workers := runtime.GOMAXPROCS(0)
	if workers < 1 {
		workers = 1
	}

	jobs := make(chan int, workers*2)
	var wg sync.WaitGroup
	wg.Add(workers)

	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			for idx := range jobs {
				out[idx] = n.Predict(inputs[idx])
			}
		}()
	}

	for i := range inputs {
		jobs <- i
	}
	close(jobs)
	wg.Wait()

	return out
}

// Optional: sequential batch predict (sometimes useful for profiling)
func (n *Network) PredictBatchSequential(inputs [][]float64) [][]float64 {
	out := make([][]float64, len(inputs))
	for i := range inputs {
		out[i] = n.Predict(inputs[i])
	}
	return out
}

// ------------------------------------------------------------
// Training
// ------------------------------------------------------------

// TrainBatch now computes gradients in parallel, then applies ONE serial weight update.
// This is the safest/standard approach: parallel compute, serial apply.
func (n *Network) TrainBatch(inputs, targets [][]float64) float64 {
	if len(inputs) != len(targets) {
		panic(fmt.Sprintf("TrainBatch: inputs len %d != targets len %d", len(inputs), len(targets)))
	}
	if len(inputs) == 0 {
		return 0
	}

	// Validate shapes early (prevents index-out-of-range deep in backprop)
	for i := range inputs {
		if len(inputs[i]) != n.InputSize {
			panic(fmt.Sprintf("TrainBatch: input[%d] length %d != InputSize %d", i, len(inputs[i]), n.InputSize))
		}
		if len(targets[i]) != n.OutputSize {
			panic(fmt.Sprintf("TrainBatch: target[%d] length %d != OutputSize %d", i, len(targets[i]), n.OutputSize))
		}
	}

	numLayers := len(n.Weights)
	batchSize := float64(len(inputs))

	// Adam step counter should advance ONCE per parameter update step.
	if n.Optimizer == OptimizerAdam {
		n.T++
	}

	// Dropout seeds are drawn serially so results don't depend on goroutine scheduling.
	seeds := make([]int64, len(inputs))
	for _, r := range n.DropoutRates {
		if r > 0 {
			for i := range seeds {
				seeds[i] = n.int63()
			}
			break
		}
	}

	workers := runtime.GOMAXPROCS(0)
	if workers > len(inputs) {
		workers = len(inputs)
	}
	// Contiguous chunks + fixed reduction order keep float sums reproducible for a given GOMAXPROCS.
	chunk := (len(inputs) + workers - 1) / workers

	type workerGrad struct {
		dW   [][][]float64
		dB   [][]float64
		loss float64
	}
	makeZeroGrads := func() ([][][]float64, [][]float64) {
		dW := make([][][]float64, numLayers)
		dB := make([][]float64, numLayers)
		for l := 0; l < numLayers; l++ {
			dW[l] = zeroMatrix(len(n.Weights[l]), len(n.Weights[l][0]))
			dB[l] = make([]float64, len(n.Biases[l]))
		}
		return dW, dB
	}

	results := make([]workerGrad, workers)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		lo, hi := w*chunk, min((w+1)*chunk, len(inputs))
		if lo >= hi {
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			dW, dB := makeZeroGrads()
			loss := 0.0
			for idx := lo; idx < hi; idx++ {
				loss += n.accumulateGradients(inputs[idx], targets[idx], seeds[idx], dW, dB)
			}
			results[w] = workerGrad{dW: dW, dB: dB, loss: loss}
		}()
	}
	wg.Wait()

	// Reduce worker gradients
	dW, dB := makeZeroGrads()
	totalLoss := 0.0
	for _, r := range results {
		if r.dW == nil {
			continue
		}
		totalLoss += r.loss
		accumulateDW(dW, r.dW)
		accumulateDB(dB, r.dB)
	}
	prepareGradients(dW, dB, n.Weights, batchSize, n.L2, n.MaxGradNorm, n.MaxGradValue)

	// Apply update (serial)
	adam := n.Optimizer == OptimizerAdam
	var bc1, bc2 float64
	if adam {
		bc1 = 1 - math.Pow(n.Beta1, float64(n.T))
		bc2 = 1 - math.Pow(n.Beta2, float64(n.T))
	}
	adamStep := func(m, v *float64, g float64) float64 {
		*m = n.Beta1**m + (1-n.Beta1)*g
		*v = n.Beta2**v + (1-n.Beta2)*g*g
		return n.LearningRate * (*m / bc1) / (math.Sqrt(*v/bc2) + n.Epsilon)
	}
	for l := 0; l < numLayers; l++ {
		for i := range dW[l] {
			for j, g := range dW[l][i] {
				if adam {
					n.Weights[l][i][j] -= adamStep(&n.MW[l][i][j], &n.VW[l][i][j], g)
				} else {
					n.Weights[l][i][j] -= n.LearningRate * g
				}
			}
			if adam {
				n.Biases[l][i] -= adamStep(&n.M[l][i], &n.V[l][i], dB[l][i])
			} else {
				n.Biases[l][i] -= n.LearningRate * dB[l][i]
			}
		}
	}

	return totalLoss / batchSize
}

// Train keeps your existing API
func (n *Network) Train(input, target []float64) float64 {
	return n.TrainBatch([][]float64{input}, [][]float64{target})
}

func (n *Network) TrainEpoch(inputs, targets [][]float64, batchSize int, shuffle bool) float64 {
	if len(inputs) != len(targets) {
		panic(fmt.Sprintf("TrainEpoch: inputs len %d != targets len %d", len(inputs), len(targets)))
	}
	if len(inputs) == 0 {
		return 0
	}
	if batchSize <= 0 {
		panic("TrainEpoch: batchSize must be positive")
	}

	indices := make([]int, len(inputs))
	for i := range indices {
		indices[i] = i
	}
	if shuffle {
		n.shuffle(indices)
	}

	totalLoss := 0.0
	for start := 0; start < len(indices); start += batchSize {
		end := start + batchSize
		if end > len(indices) {
			end = len(indices)
		}
		batchInputs := make([][]float64, end-start)
		batchTargets := make([][]float64, end-start)
		for i, idx := range indices[start:end] {
			batchInputs[i] = inputs[idx]
			batchTargets[i] = targets[idx]
		}
		// Weight by batch size so a smaller last batch doesn't skew the mean.
		totalLoss += n.TrainBatch(batchInputs, batchTargets) * float64(len(batchInputs))
	}

	return totalLoss / float64(len(inputs))
}

func (n *Network) Evaluate(inputs, targets [][]float64) Evaluation {
	if len(inputs) != len(targets) {
		panic(fmt.Sprintf("Evaluate: inputs len %d != targets len %d", len(inputs), len(targets)))
	}
	if len(inputs) == 0 {
		return Evaluation{}
	}

	outputs := n.PredictBatch(inputs)
	totalLoss := 0.0
	correct := 0
	for i, out := range outputs {
		if len(targets[i]) != n.OutputSize {
			panic(fmt.Sprintf("Evaluate: target[%d] length %d != OutputSize %d", i, len(targets[i]), n.OutputSize))
		}
		totalLoss += n.LossFunc(out, targets[i])
		if predictionMatches(out, targets[i]) {
			correct++
		}
	}

	return Evaluation{
		Loss:     totalLoss / float64(len(inputs)),
		Accuracy: float64(correct) / float64(len(inputs)),
		Correct:  correct,
		Total:    len(inputs),
	}
}

// accumulateGradients runs forward+backward for one sample, adds its gradients into dW/dB
// and returns the sample loss. It only reads weights, so it is safe to call concurrently.
// dropoutSeed seeds this sample's dropout masks (unused when dropout is off).
func (n *Network) accumulateGradients(input, target []float64, dropoutSeed int64, dW [][][]float64, dB [][]float64) float64 {
	numLayers := len(n.Weights)

	// Forward pass caches
	layerInputs := make([][]float64, numLayers)
	layerActivations := make([][]float64, numLayers+1)
	dropoutMasks := make([][]float64, numLayers)
	layerActivations[0] = input
	var rng *rand.Rand

	for i := 0; i < numLayers; i++ {
		z := computeLayerInput(layerActivations[i], n.Weights[i], n.Biases[i])
		layerInputs[i] = z

		if n.IsSoftmaxOut && i == numLayers-1 {
			layerActivations[i+1] = softmax(z)
		} else {
			layerActivations[i+1] = applyActivation(z, n.Activations[i])
		}
		if i < numLayers-1 && n.DropoutRates[i] > 0 {
			if rng == nil {
				rng = rand.New(rand.NewSource(dropoutSeed))
			}
			layerActivations[i+1], dropoutMasks[i] = applyDropout(layerActivations[i+1], n.DropoutRates[i], rng)
		}
	}

	output := layerActivations[numLayers]
	loss := n.LossFunc(output, target)
	errors := n.LossDerivative(output, target)

	// Backprop
	deltas := make([][]float64, numLayers)
	last := numLayers - 1
	deltas[last] = make([]float64, len(errors))
	switch {
	case n.LossName == LossCrossEntropy && (n.IsSoftmaxOut || n.OutputActivation == Sigmoid):
		// softmax/sigmoid + CE: dL/dz = pred - target
		copy(deltas[last], errors)
	case n.IsSoftmaxOut:
		// softmax Jacobian: dL/dz_i = p_i * (e_i - sum_j e_j p_j)
		dot := 0.0
		for j := range errors {
			dot += errors[j] * output[j]
		}
		for i := range errors {
			deltas[last][i] = output[i] * (errors[i] - dot)
		}
	default:
		for i := range errors {
			deltas[last][i] = errors[i] * n.ActivationPrimes[last](layerInputs[last][i])
		}
	}

	for l := numLayers - 2; l >= 0; l-- {
		deltas[l] = make([]float64, len(n.Biases[l]))
		for i := range deltas[l] {
			sum := 0.0
			for j := 0; j < len(deltas[l+1]); j++ {
				sum += deltas[l+1][j] * n.Weights[l+1][j][i]
			}
			deltas[l][i] = sum * n.ActivationPrimes[l](layerInputs[l][i])
			if dropoutMasks[l] != nil {
				deltas[l][i] *= dropoutMasks[l][i]
			}
		}
	}

	for l := 0; l < numLayers; l++ {
		for i := range dW[l] {
			d := deltas[l][i]
			for j := range dW[l][i] {
				dW[l][i][j] += d * layerActivations[l][j]
			}
			dB[l][i] += d
		}
	}

	return loss
}

func accumulateDW(dst, src [][][]float64) {
	for l := range dst {
		for i := range dst[l] {
			for j := range dst[l][i] {
				dst[l][i][j] += src[l][i][j]
			}
		}
	}
}

func accumulateDB(dst, src [][]float64) {
	for l := range dst {
		for i := range dst[l] {
			dst[l][i] += src[l][i]
		}
	}
}

// ------------------------------------------------------------
// Save / Load
// ------------------------------------------------------------

func (n *Network) SaveWeights(filename string) error {
	params := NetworkParams{
		InputSize:       n.InputSize,
		HiddenSizes:     n.HiddenSizes,
		OutputSize:      n.OutputSize,
		LearningRate:    n.LearningRate,
		ActivationNames: n.ActivationNames,
		Weights:         n.Weights,
		Biases:          n.Biases,
		LossName:        n.LossName,
		Optimizer:       n.Optimizer,
		Seed:            n.Seed,
		UseSeed:         n.UseSeed,
		L2:              n.L2,
		MaxGradNorm:     n.MaxGradNorm,
		MaxGradValue:    n.MaxGradValue,
		DropoutRates:    n.DropoutRates,
	}
	data, err := json.MarshalIndent(params, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filename, data, 0644)
}

func (n *Network) LoadWeights(filename string) error {
	data, err := os.ReadFile(filename)
	if err != nil {
		return err
	}
	var params NetworkParams
	if err := json.Unmarshal(data, &params); err != nil {
		return err
	}
	if params.InputSize != n.InputSize || params.OutputSize != n.OutputSize {
		return fmt.Errorf("mismatch network size")
	}
	if !sameInts(params.HiddenSizes, n.HiddenSizes) {
		return fmt.Errorf("mismatch hidden layer sizes")
	}
	if params.LossName != "" && params.LossName != n.LossName {
		return fmt.Errorf("mismatch loss function")
	}
	if len(params.ActivationNames) > 0 && !sameStrings(params.ActivationNames, n.ActivationNames) {
		return fmt.Errorf("mismatch activation functions")
	}
	if params.Optimizer != "" && params.Optimizer != n.Optimizer {
		return fmt.Errorf("mismatch optimizer")
	}
	if err := validateParameterShapes(params.Weights, params.Biases, append(append([]int{n.InputSize}, n.HiddenSizes...), n.OutputSize)); err != nil {
		return err
	}
	if params.LearningRate > 0 {
		n.LearningRate = params.LearningRate
	}
	n.Weights = params.Weights
	n.Biases = params.Biases
	n.L2 = params.L2
	n.MaxGradNorm = params.MaxGradNorm
	n.MaxGradValue = params.MaxGradValue
	if len(params.DropoutRates) > 0 {
		n.DropoutRates = normalizeDropoutRates(params.DropoutRates, len(n.Weights))
	}
	// Adam moments belong to the old weights; start fresh.
	if n.Optimizer == OptimizerAdam {
		n.resetAdam()
	}
	return nil
}

// ------------------------------------------------------------
// Loss Functions
// ------------------------------------------------------------

func mseLoss(pred, target []float64) float64 {
	sum := 0.0
	for i := range pred {
		diff := pred[i] - target[i]
		sum += diff * diff
	}
	return sum / float64(len(pred))
}

func mseLossDeriv(pred, target []float64) []float64 {
	grad := make([]float64, len(pred))
	for i := range pred {
		grad[i] = (pred[i] - target[i]) * 2.0 / float64(len(pred))
	}
	return grad
}

// crossEntropyLoss is categorical cross-entropy (softmax outputs).
func crossEntropyLoss(pred, target []float64) float64 {
	const eps = 1e-12
	sum := 0.0
	for i := range pred {
		p := math.Min(math.Max(pred[i], eps), 1-eps)
		sum += -target[i] * math.Log(p)
	}
	return sum
}

// binaryCrossEntropyLoss is the sum of per-output binary cross-entropy (sigmoid outputs).
// Summed (not averaged) so it matches the pred-target gradient used in backprop.
func binaryCrossEntropyLoss(pred, target []float64) float64 {
	const eps = 1e-12
	sum := 0.0
	for i := range pred {
		p := math.Min(math.Max(pred[i], eps), 1-eps)
		sum += -(target[i]*math.Log(p) + (1-target[i])*math.Log(1-p))
	}
	return sum
}

func crossEntropyLossDeriv(pred, target []float64) []float64 {
	grad := make([]float64, len(pred))
	for i := range pred {
		grad[i] = pred[i] - target[i]
	}
	return grad
}

// ------------------------------------------------------------
// Helpers
// ------------------------------------------------------------

func validateConfig(config NetworkConfig) {
	if config.InputSize <= 0 {
		panic("InputSize must be positive")
	}
	if config.OutputSize <= 0 {
		panic("OutputSize must be positive")
	}
	if config.LearningRate <= 0 {
		panic("LearningRate must be positive")
	}
	for i, size := range config.HiddenSizes {
		if size <= 0 {
			panic(fmt.Sprintf("HiddenSizes[%d] must be positive", i))
		}
	}
	if config.L2 < 0 {
		panic("L2 must be non-negative")
	}
	if config.MaxGradNorm < 0 {
		panic("MaxGradNorm must be non-negative")
	}
	if config.MaxGradValue < 0 {
		panic("MaxGradValue must be non-negative")
	}
	numLayers := len(config.HiddenSizes) + 1
	if len(config.Activations) != numLayers {
		panic("activationFuncs must match the number of layers = len(hiddenSizes)+1")
	}
	outputActivation := config.Activations[numLayers-1]
	if config.Loss == LossCrossEntropy && outputActivation != Sigmoid && outputActivation != Softmax {
		panic("CrossEntropy requires Sigmoid or Softmax output activation")
	}
	if outputActivation == Softmax && config.OutputSize < 2 {
		panic("Softmax output requires OutputSize >= 2")
	}
	if len(config.DropoutRates) != 0 && len(config.DropoutRates) != len(config.HiddenSizes) && len(config.DropoutRates) != numLayers {
		panic("DropoutRates length must be 0, len(hiddenSizes), or number of layers")
	}
	for i, rate := range config.DropoutRates {
		if rate < 0 || rate >= 1 {
			panic(fmt.Sprintf("DropoutRates[%d] must be in [0, 1)", i))
		}
	}
	if len(config.DropoutRates) == numLayers && config.DropoutRates[numLayers-1] != 0 {
		panic("output layer dropout is not supported")
	}
}

func normalizeDropoutRates(rates []float64, numLayers int) []float64 {
	normalized := make([]float64, numLayers)
	if len(rates) == 0 {
		return normalized
	}
	if len(rates) == numLayers {
		copy(normalized, rates)
		normalized[numLayers-1] = 0
		return normalized
	}
	copy(normalized, rates)
	return normalized
}

func (n *Network) initWeights(rows, cols int, actType string) [][]float64 {
	mat := make([][]float64, rows)
	var scale float64
	switch actType {
	case ReLU:
		scale = math.Sqrt(2.0 / float64(cols))
	default:
		scale = math.Sqrt(1.0 / float64(cols))
	}
	for i := 0; i < rows; i++ {
		mat[i] = make([]float64, cols)
		for j := 0; j < cols; j++ {
			mat[i][j] = n.normFloat64() * scale
		}
	}
	return mat
}

func (n *Network) randomArray(size int) []float64 {
	arr := make([]float64, size)
	for i := 0; i < size; i++ {
		arr[i] = n.normFloat64() * 0.1
	}
	return arr
}

func (n *Network) normFloat64() float64 {
	n.rngMu.Lock()
	defer n.rngMu.Unlock()
	return n.rng.NormFloat64()
}

func (n *Network) int63() int64 {
	n.rngMu.Lock()
	defer n.rngMu.Unlock()
	return n.rng.Int63()
}

func (n *Network) shuffle(values []int) {
	n.rngMu.Lock()
	defer n.rngMu.Unlock()
	n.rng.Shuffle(len(values), func(i, j int) {
		values[i], values[j] = values[j], values[i]
	})
}

func applyDropout(values []float64, rate float64, rng *rand.Rand) ([]float64, []float64) {
	out := make([]float64, len(values))
	mask := make([]float64, len(values))
	keepScale := 1.0 / (1.0 - rate)
	for i, v := range values {
		if rng.Float64() < rate {
			mask[i] = 0
			out[i] = 0
			continue
		}
		mask[i] = keepScale
		out[i] = v * keepScale
	}
	return out, mask
}

func zeroMatrix(rows, cols int) [][]float64 {
	mat := make([][]float64, rows)
	for i := range mat {
		mat[i] = make([]float64, cols)
	}
	return mat
}

func sameInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func sameStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func prepareGradients(dW [][][]float64, dB [][]float64, weights [][][]float64, batchSize, l2, maxNorm, maxValue float64) {
	for l := range dW {
		for i := range dW[l] {
			for j := range dW[l][i] {
				dW[l][i][j] /= batchSize
				if l2 > 0 {
					dW[l][i][j] += l2 * weights[l][i][j]
				}
			}
			dB[l][i] /= batchSize
		}
	}

	if maxNorm > 0 {
		clipGradientsByNorm(dW, dB, maxNorm)
	}
	if maxValue > 0 {
		clipGradientsByValue(dW, dB, maxValue)
	}
}

func clipGradientsByNorm(dW [][][]float64, dB [][]float64, maxNorm float64) {
	sumSquares := 0.0
	for l := range dW {
		for i := range dW[l] {
			for j := range dW[l][i] {
				sumSquares += dW[l][i][j] * dW[l][i][j]
			}
			sumSquares += dB[l][i] * dB[l][i]
		}
	}
	norm := math.Sqrt(sumSquares)
	if norm <= maxNorm || norm == 0 {
		return
	}
	scale := maxNorm / norm
	for l := range dW {
		for i := range dW[l] {
			for j := range dW[l][i] {
				dW[l][i][j] *= scale
			}
			dB[l][i] *= scale
		}
	}
}

func clipGradientsByValue(dW [][][]float64, dB [][]float64, maxValue float64) {
	for l := range dW {
		for i := range dW[l] {
			for j := range dW[l][i] {
				dW[l][i][j] = clamp(dW[l][i][j], -maxValue, maxValue)
			}
			dB[l][i] = clamp(dB[l][i], -maxValue, maxValue)
		}
	}
}

func clamp(x, minValue, maxValue float64) float64 {
	if x < minValue {
		return minValue
	}
	if x > maxValue {
		return maxValue
	}
	return x
}

func predictionMatches(pred, target []float64) bool {
	if len(pred) == 1 {
		predicted := 0.0
		if pred[0] >= 0.5 {
			predicted = 1.0
		}
		expected := 0.0
		if target[0] >= 0.5 {
			expected = 1.0
		}
		return predicted == expected
	}
	return argMax(pred) == argMax(target)
}

func argMax(values []float64) int {
	idx := 0
	maxVal := values[0]
	for i, v := range values {
		if v > maxVal {
			maxVal = v
			idx = i
		}
	}
	return idx
}

func validateParameterShapes(weights [][][]float64, biases [][]float64, layerSizes []int) error {
	numLayers := len(layerSizes) - 1
	if len(weights) != numLayers {
		return fmt.Errorf("weights layer count %d != expected %d", len(weights), numLayers)
	}
	if len(biases) != numLayers {
		return fmt.Errorf("biases layer count %d != expected %d", len(biases), numLayers)
	}

	for l := 0; l < numLayers; l++ {
		if len(weights[l]) != layerSizes[l+1] {
			return fmt.Errorf("weights[%d] rows %d != expected %d", l, len(weights[l]), layerSizes[l+1])
		}
		if len(biases[l]) != layerSizes[l+1] {
			return fmt.Errorf("biases[%d] length %d != expected %d", l, len(biases[l]), layerSizes[l+1])
		}
		for i := range weights[l] {
			if len(weights[l][i]) != layerSizes[l] {
				return fmt.Errorf("weights[%d][%d] cols %d != expected %d", l, i, len(weights[l][i]), layerSizes[l])
			}
		}
	}

	return nil
}

func computeLayerInput(a []float64, w [][]float64, b []float64) []float64 {
	z := make([]float64, len(b))
	for i := range z {
		sum := b[i]
		for j := range a {
			sum += w[i][j] * a[j]
		}
		z[i] = sum
	}
	return z
}

func applyActivation(z []float64, act func(float64) float64) []float64 {
	a := make([]float64, len(z))
	for i := range z {
		a[i] = act(z[i])
	}
	return a
}
