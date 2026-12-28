package storage

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/shreyghildiyal/goNeuralNet/activation"
	"github.com/shreyghildiyal/goNeuralNet/neuralObjects"
	nn_store "github.com/shreyghildiyal/goNeuralNet/protos/neuralnetwork/v1"
	"golang.org/x/exp/constraints"
	"google.golang.org/protobuf/proto"
)

func ActivationToProto(actFunc activation.FunctionType) nn_store.ActivationFunction {
	switch actFunc {
	case activation.FastSigmoid:
		return nn_store.ActivationFunction_ACTIVATION_FUNCTION_FAST_SIGMOID
	case activation.ReLU:
		return nn_store.ActivationFunction_ACTIVATION_FUNCTION_RELU
	default:
		return nn_store.ActivationFunction_ACTIVATION_FUNCTION_UNSPECIFIED
	}
}

func ActivationFromProto(actFunc nn_store.ActivationFunction) (activation.FunctionType, error) {
	switch actFunc {
	case nn_store.ActivationFunction_ACTIVATION_FUNCTION_FAST_SIGMOID:
		return activation.FastSigmoid, nil
	case nn_store.ActivationFunction_ACTIVATION_FUNCTION_RELU:
		return activation.ReLU, nil
	default:
		return 0, fmt.Errorf("unsupported activation function: %v", actFunc)
	}
}

func SerializeNN_MNIST(nn *neuralObjects.Network) *nn_store.Network {
	store := nn_store.Network{
		LearningRate: nn.GetLearningRate(),
		Layers:       []*nn_store.Layer{},
		InputConfig:  &nn_store.InputConfig{},
		OutputConfig: &nn_store.OutputConfig{},
	}

	// layers
	for i := 0; i < nn.GetLayerCount(); i++ {
		l := toStoreLayer(nn.GetLayer(i), int32(i))
		store.Layers = append(store.Layers, l)
	}

	// input configs
	expectedMin := 0.0
	expectedMax := 1.0
	for i := 0; i < len(nn.GetInputLayer().GetBiases()); i++ {
		store.InputConfig.Features = append(store.InputConfig.Features, &nn_store.InputFeature{
			Name:        fmt.Sprintf("pixel%d", i),
			Unit:        "brightness",
			ExpectedMin: &expectedMin,
			ExpectedMax: &expectedMax,
		})
	}

	// output configs

	store.OutputConfig.Interpretation = nn_store.OutputInterpretation_OUTPUT_INTERPRETATION_MULTICLASS
	store.OutputConfig.OutputNames = getMNISTOutputNames()

	return &store
}

func getMNISTOutputNames() []string {
	ret := []string{}

	for i := 0; i < 10; i++ {
		ret = append(ret, fmt.Sprint(i))
	}
	return ret
}

func toStoreLayer(layer *neuralObjects.NeuralLayer, layerNumber int32) *nn_store.Layer {
	weights := layer.GetWeights()
	storeLayer := nn_store.Layer{
		LayerNumber:        layerNumber,
		ActivationFunction: ActivationToProto(layer.GetActivationFunction()),
		NodeCount:          int32(len(layer.GetBiases())),
		InputCount:         int32(len(weights[0])),
		Weights:            flatten2DArr(weights),
		Biases:             layer.GetBiases(),
	}
	return &storeLayer
}

func flatten2DArr[N constraints.Integer | constraints.Float](arr [][]N) []N {
	rows := len(arr)
	cols := len(arr[0])
	flatArr := make([]N, rows*cols)

	for row := 0; row < rows; row++ {
		for col := 0; col < cols; col++ {
			flatArr[row*cols+col] = arr[row][col]
		}
	}
	return flatArr
}

func SaveNetwork(network *nn_store.Network, path string) error {
	data, err := proto.Marshal(network)
	if err != nil {
		return fmt.Errorf("marshal network: %w", err)
	}

	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("create directory: %w", err)
	}

	if err := os.WriteFile(path, data, 0644); err != nil {
		return fmt.Errorf("write network file: %w", err)
	}

	return nil
}

func ReadNetwork(path string) (*nn_store.Network, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read network file: %w", err)
	}

	network := &nn_store.Network{}
	if err := proto.Unmarshal(data, network); err != nil {
		return nil, fmt.Errorf("unmarshal network: %w", err)
	}

	return network, nil
}

func DeserializeNetwork(store *nn_store.Network) (*neuralObjects.Network, error) {
	// nn := neuralObjects.NewNetwork()
	layers := make([]neuralObjects.NeuralLayer, len(store.Layers))

	for i, l := range store.Layers {
		layer, err := fromStoreLayer(l)
		if err != nil {
			return &neuralObjects.Network{}, err
		}
		layers[i] = layer
	}

	nn := neuralObjects.LoadNetwork(layers, store.LearningRate)

	return nn, nil
}

func fromStoreLayer(sLayer *nn_store.Layer) (neuralObjects.NeuralLayer, error) {

	actFunc, err := ActivationFromProto(sLayer.ActivationFunction)
	if err != nil {
		return neuralObjects.NeuralLayer{}, err
	}
	layer := neuralObjects.NewNeuralLayer(int(sLayer.NodeCount), int(sLayer.InputCount), actFunc)

	weights, err := to2DArray(sLayer.Weights, int(sLayer.NodeCount), int(sLayer.InputCount))
	if err != nil {
		return neuralObjects.NeuralLayer{}, err
	}
	layer.SetWeights(weights)
	if len(sLayer.Biases) != int(sLayer.NodeCount) {
		return neuralObjects.NeuralLayer{}, fmt.Errorf(
			"bias count mismatch: expected %d, got %d",
			sLayer.NodeCount, len(sLayer.Biases),
		)
	} else {
		layer.SetBiases(sLayer.Biases)
	}

	return layer, nil
}

func to2DArray[N constraints.Float | constraints.Integer](arr []N, rows, cols int) ([][]N, error) {
	if len(arr) != int(rows*cols) {
		return [][]N{}, fmt.Errorf("The dimensions of the target 2d matrix doesnt match number of entries in the flat arr. %d * %d = %d != %d", rows, cols, rows*cols, len(arr))
	}
	newArr := make([][]N, rows)
	for row := 0; row < rows; row++ {
		newArr[row] = make([]N, cols)
		for col := 0; col < cols; col++ {
			newArr[row][col] = arr[row*cols+col]
		}
	}
	return newArr, nil
}
