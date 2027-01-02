# goNeuralNet

A feed-forward neural network implementation written in Go from scratch, currently focused on training, evaluating, and serializing models. It uses the handwritten digit recognition dataset as the POC. Some early scaffolding for ARFF multi-label datasets is being built.

## Features

- **Feed-forward network & backpropagation** (`neuralObjects`): Configurable layer sizes, mini-batch gradient accumulation/updates, validation splitting, early stopping (`Patience`), and best-epoch model cloning.
- **Activation functions** (`activation`): `FastSigmoid` activation and derivative implemented and tested (`ReLU` defined in enums/schema).
- **Evaluation metrics** (`evaluation_utils`): Confusion matrix and argmax accuracy for multiclass classification, plus threshold-based `Precision`, `Recall`, and `MicroF1` for multi-label tasks.
- **Dataset loaders** (`fileUtils`): Binary IDX parser for MNIST images and labels, plus an in-progress ARFF parser.
- **Model persistence** (`storage`, `protos/neuralnetwork/v1`): Protocol Buffer serialization/deserialization (`.sgnn`) storing weights, biases, learning rate, activation types, and input/output metadata.

## Project Structure

```text
goNeuralNet/
├── main.go                          # Entry point running MNIST training and evaluation
├── go.mod / go.sum                  # Go 1.23 module definition and dependencies
├── activation/                      # Activation functions and unit tests
├── evaluation_utils/                # Argmax accuracy, confusion matrix, precision/recall/micro-F1
├── fileUtils/                       # MNIST IDX binary readers and ARFF reader stub
├── neuralObjects/                   # Network and NeuralLayer training/inference logic
├── protos/neuralnetwork/v1/         # Protobuf schema (neural_net.proto) and generated Go code
├── storage/                         # Protobuf serialization/deserialization (.sgnn)
├── utils/                           # Normalization, shuffling, argmax, matrix/math helpers & tests
├── datasets/                        # MNIST IDX files and Yeast protein ARFF dataset
└── data/                            # Saved serialized model (networkMNIST.sgnn)
```

## Packages

| Package | Path | Responsibility |
|---|---|---|
| `main` | `main.go` | Loads MNIST data, normalizes inputs/labels, trains a `[784, 80, 20, 15, 10]` network, and prints test accuracy. |
| `neuralObjects` | `neuralObjects/` | `Network` and `NeuralLayer` forward pass, backpropagation, `Train2` loop with validation/early stopping, and `Clone`/`LoadNetwork`. |
| `activation` | `activation/` | `FunctionType` (`FastSigmoid`, `ReLU`), `Activate`, and `Derivative`. |
| `evalutils` | `evaluation_utils/` | `EvalNetwork` interface, `GetArgmaxAccuracy`, `GenerateConfusionMatrix`, `GetPredictionMatches`, `MicroF1`, `Precision`, and `Recall`. |
| `fileutils` | `fileUtils/` | `ReadMNISTImages`, `ReadMNISTLabels`, and `ReadArffFile` (WIP). |
| `storage` | `storage/` | `SerializeNN_MNIST`, `DeserializeNetwork`, `SaveNetwork`, and `ReadNetwork`. |
| `nn_store` | `protos/neuralnetwork/v1/` | Generated Protobuf types for `Network`, `Layer`, `InputConfig`, and `OutputConfig`. |
| `utils` | `utils/` | `ImageNormalizer`, `NormalizeLabels`, `PermutatedIndices`, `GetSliceForIndices`, `ArgMax`, `Copy2DArray`, and matrix/math utilities. |

## Datasets & Saved Artifacts

- `datasets/train-images.idx3-ubyte` & `datasets/train-labels.idx1-ubyte`: MNIST training set.
- `datasets/t10k-images.idx3-ubyte` & `datasets/t10k-labels.idx1-ubyte`: MNIST 10k test set.
- `datasets/dataset_40597_yeast_protein.arff`: Yeast protein dataset (ARFF format, for planned multi-label support).
- `data/networkMNIST.sgnn`: Pre-serialized MNIST neural network in Protobuf binary format.

## Prerequisites

- **Go 1.23+**

## Usage & Commands

Run commands from the repository root so relative paths to `datasets/` and `data/` resolve properly.

### Run MNIST Training & Evaluation

```sh
go run .
```

Default configuration in `main.go` (`RunMNISTTraining(false)`):
- Architecture: `[784, 80, 20, 15, 10]` with learning rate `0.5`
- Training config: `MaxEpochs: 20`, `BatchSize: 500`, `ValidationSetSize: 10000`, `Patience: 8`, evaluated via `ArgMaxAccuracy`
- To save the trained model to `data/networkMNIST.sgnn`, pass `true` to `RunMNISTTraining(true)` in `main.go`.

### Build

```sh
go build ./...
```

### Run Tests

```sh
go test ./...
```

For verbose output:

```sh
go test -v ./...
```