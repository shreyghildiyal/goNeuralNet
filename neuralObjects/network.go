package neuralObjects

import (
	"fmt"
	"time"

	"github.com/shreyghildiyal/goNeuralNet/activation"
	evalutils "github.com/shreyghildiyal/goNeuralNet/evaluation_utils"
	"github.com/shreyghildiyal/goNeuralNet/utils"
)

type EvaluationMethod int

const (
	ArgMaxAccuracy EvaluationMethod = iota
	MicroF1
	MacroF1
	ExactMatch
	HammingLoss
	MAE
	MSE
	RMSE
	R2
)

type OptimizationDirection int

const (
	Maximize OptimizationDirection = iota
	Minimize
)

type EvaluationConfig struct {
	Method    EvaluationMethod
	Threshold float64
}

type Network struct {
	layers       []NeuralLayer
	learningRate float64
}

type TrainingConfigs struct {
	MaxEpochs         int
	BatchSize         int
	ValidationSetSize int
	Patience          int
	EvaluationConf    EvaluationConfig
}

func NewNetwork(layerCounts []int, learningRate float64) Network {
	network := Network{}
	// network.layers = NewNeuralLayer(inputLayerNodeCount, 0, activation.FastSigmoid)

	// prevNodeCount := inputLayerNodeCount
	prevNodeCount := 1

	for _, layerNodeCount := range layerCounts {
		network.layers = append(network.layers, NewNeuralLayer(layerNodeCount, prevNodeCount, activation.FastSigmoid))
		prevNodeCount = layerNodeCount
	}
	network.learningRate = learningRate

	// network.outputLayer = NewNeuralLayer(outputLayerNodeCount, prevNodeCount, activation.FastSigmoid)
	return network
}

func (network *Network) GetOuputLayer() *NeuralLayer {
	return &network.layers[len(network.layers)-1]
}

func (network *Network) GetInputLayer() *NeuralLayer {
	return &network.layers[0]
}

func (network *Network) GetLayer(i int) *NeuralLayer {
	return &network.layers[i]
}

func (network *Network) GetLayerCount() int {
	return len(network.layers)
}

func (network *Network) Train2(images, labels [][]float64, trainingConf TrainingConfigs) (Network, error) {
	trainingStartStamp := time.Now()
	if trainingConf.ValidationSetSize > len(images) {
		return Network{}, fmt.Errorf("The validation set size (%d) is larger than the total images (%d)", trainingConf.ValidationSetSize, len(images))
	}

	scrambledIndices := utils.PermutatedIndices(len(images))

	trainingImages := utils.GetSliceForIndices(images, scrambledIndices[trainingConf.ValidationSetSize:])
	trainingLabels := utils.GetSliceForIndices(labels, scrambledIndices[trainingConf.ValidationSetSize:])

	validationImages := utils.GetSliceForIndices(images, scrambledIndices[0:trainingConf.ValidationSetSize])
	validationLabels := utils.GetSliceForIndices(labels, scrambledIndices[0:trainingConf.ValidationSetSize])

	bestScore := 0.0
	bestEpoch := 0
	bestNetwork := network.Clone()

	for epoch := 0; epoch < trainingConf.MaxEpochs; epoch++ {
		epochStartStamp := time.Now()
		fmt.Println("Epoch", epoch)
		// do training
		for j := 0; j < len(trainingImages); j += trainingConf.BatchSize {
			// fmt.Printf("Runningbatch with params epoch: %d | j: %d | batchSize: %d\n ", i, j, batchSize)
			network.runBatch(trainingImages, trainingLabels, j, trainingConf.BatchSize)
		}
		epochTrainingEndTime := time.Now()
		fmt.Println("Epoch", epoch, "trainig time", epochTrainingEndTime.Sub(epochStartStamp).Milliseconds(), "miliseconds")
		// do validation
		// confusionMatrix := network.GetConfusionMatrix(validationImages, validationLabels)
		score, err := network.GetValidationScore(validationImages, validationLabels, trainingConf.EvaluationConf)
		if err != nil {
			return Network{}, err
		}
		fmt.Println("Epoch:", epoch, "Accuracy:", score)
		if score > bestScore || epoch == 0 {
			bestScore = score
			bestEpoch = epoch
			bestNetwork = network.Clone()
		}
		fmt.Println("best Epoch:", bestEpoch, "bestAccuracy:", bestScore)
		epochEndTime := time.Now()
		fmt.Println("Epoch ", epoch, "total time", epochEndTime.Sub(epochStartStamp).Milliseconds(), "miliseconds")

		if epoch-bestEpoch > trainingConf.Patience {
			fmt.Println("The network seems to have platueued. Breaking at epoch", epoch)
			break
		}
	}
	trainingEndStamp := time.Now()
	fmt.Println("Total Training Time: ", trainingEndStamp.Sub(trainingStartStamp).Milliseconds(), "miliseconds")
	return bestNetwork, nil
}

func (nn *Network) GetValidationScore(images, labels [][]float64, evalConf EvaluationConfig) (float64, error) {

	switch evalConf.Method {
	case ArgMaxAccuracy:
		return evalutils.GetArgmaxAccuracy(images, labels, nn), nil
	default:
		return 0, fmt.Errorf("Unsupported evaluation method %d", evalConf.Method)
	}

}

func (network *Network) GetConfusionMatrix(images, labels [][]float64) [][]int {
	mat := make([][]int, len(labels[0]))
	for i := range mat {
		mat[i] = make([]int, len(labels[0]))
	}

	for i, img := range images {
		expectedOutput := labels[i]
		actualOutput := network.GetResult(img)
		expectedOut := utils.MaxIndex(expectedOutput)
		actualOut := utils.MaxIndex(actualOutput)
		mat[expectedOut][actualOut]++
	}
	return mat
}

func (network *Network) runBatch(images [][]float64, labels [][]float64, startIndex, batchsize int) {

	// create an array to hold the total errors we see
	// errArr := make([]float64, len(network.layers[len(network.layers)-1].weights))

	for i := 0; i < batchsize && startIndex+i < len(images); i++ {
		network.forwardPass(images[startIndex+i])
		network.backPropagate(labels[startIndex+i])
		// if i%100 == 0

		// if startIndex+i == 101 { // Just print for the first image of the batch
		// fmt.Printf("Outputs: v%0.3f | Target: v%0.3f | Output Deltas: v%0.6f | i: %d | startIndex: %d\n",
		// 	network.layers[len(network.layers)-1].lastOutputs, labels[startIndex+i], network.layers[len(network.layers)-1].currentBiasErrors, i, startIndex)
		// }

	}

	for i := 1; i < len(network.layers); i++ {
		network.layers[i].ApplyAndResetGradients(float64(batchsize), network.learningRate)
	}
}

func (network *Network) backPropagate(targetLabel []float64) {

	errSlice := make([]float64, len(targetLabel))

	layersCount := len(network.layers)

	for i := 0; i < len(targetLabel); i++ {
		errSlice[i] = targetLabel[i] - network.layers[layersCount-1].lastOutputs[i]
	}

	for i := len(network.layers) - 1; i > 0; i-- {
		errSlice = network.layers[i].BackPropagate(errSlice, &network.layers[i-1])
	}

	// panic("unimplemeted")
}

func (network *Network) forwardPass(input []float64) {

	// set the values as the output of the input layer
	for i := range network.layers[0].lastOutputs {
		network.layers[0].lastOutputs[i] = input[i]
	}

	for i := 1; i < len(network.layers); i++ {
		network.layers[i].ForwardUpdate(&network.layers[i-1])
	}
}

func (network *Network) GetResult(input []float64) []float64 {

	network.forwardPass(input)

	result := make([]float64, len(network.layers[len(network.layers)-1].lastOutputs))
	copy(result, network.layers[len(network.layers)-1].lastOutputs)
	return result
}

func (network *Network) Clone() Network {
	clonedLayers := make([]NeuralLayer, len(network.layers))

	for i, layer := range network.layers {
		clonedLayers[i] = layer.Clone()
	}

	newNetwork := Network{
		layers:       clonedLayers,
		learningRate: network.learningRate,
	}
	return newNetwork
}

func (nn *Network) GetLearningRate() float64 {
	return nn.learningRate
}

func LoadNetwork(layers []NeuralLayer, learningRate float64) *Network {
	nn := Network{}
	nn.layers = layers
	nn.learningRate = learningRate
	return &nn
}
