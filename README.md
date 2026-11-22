# Neural Network

Simple neural network implementation in Golang.

This project contains:
- A fully connected feed-forward neural network
- Support for multiple activation functions (ReLU, Sigmoid, Tanh, Linear, Softmax)
- Multiple loss functions (MSE, Cross-Entropy)
- Two optimization options (SGD and Adam)
- Config-based network creation and repeatable seeded initialization
- Mini-batch epoch training, prediction batches, and evaluation helpers
- Gradient clipping, L2 regularization, and hidden-layer dropout
- Saving and loading model weights with metadata validation (JSON)
- Text utilities for bag-of-words and negation handling
- Example scripts for MNIST and IMDB sentiment classification

## Installation

```sh
go get github.com/mg52/neuralnet
```

## Example

```go
net := neuralnet.NewNetwork(
    784,
    []int{32, 16},
    10,
    []string{"ReLU", "ReLU", "Softmax"},
    0.01,
    "CrossEntropy",
    "Adam",
)

output := net.Predict(inputVector)
```

## Config Example

```go
net := neuralnet.NewNetworkFromConfig(neuralnet.NetworkConfig{
    InputSize:    784,
    HiddenSizes:  []int{64, 32},
    OutputSize:   10,
    Activations:  []string{neuralnet.ReLU, neuralnet.ReLU, neuralnet.Softmax},
    LearningRate: 0.001,
    Loss:         neuralnet.LossCrossEntropy,
    Optimizer:    neuralnet.OptimizerAdam,
    UseSeed:      true,
    Seed:         42,
    MaxGradNorm:  5,
    L2:           0.0001,
    DropoutRates: []float64{0.2, 0.2},
})

loss := net.TrainEpoch(trainX, trainY, 64, true)
eval := net.Evaluate(testX, testY)
fmt.Println(loss, eval.Accuracy)
```

### Test

```shell
go test -coverprofile=coverage.out -v -race ./...
```

## License

MIT © mg52
