package main

import (
	"fmt"

	evalutils "github.com/shreyghildiyal/goNeuralNet/evaluation_utils"
	fileutils "github.com/shreyghildiyal/goNeuralNet/fileUtils"
	"github.com/shreyghildiyal/goNeuralNet/neuralObjects"
	"github.com/shreyghildiyal/goNeuralNet/storage"
	"github.com/shreyghildiyal/goNeuralNet/utils"
	// "github.com/shreyghildiyal/goNeuralNet/neuralObjects"
)

func main() {
	fmt.Println("Hello World")

	RunMNISTTraining(false)

}

func RunMNISTTraining(storeNN bool) {

	labels, images := LoadMNISTTrainingData()
	testLabels, testImages := LoadMNISTTestingData()

	if len(labels) != len(images) {
		fmt.Println("Training Label and image counts dont match. labels", len(labels), "images", len(images))
		return
	}

	if len(testLabels) != len(testImages) {
		fmt.Println("Testing Label and image counts dont match. labels", len(labels), "images", len(images))
		return
	}

	labelArr := utils.NormalizeLabels(labels, 10) // converts the labels into an array of ten float64 values. all except one are set to zero.
	testLabelArr := utils.NormalizeLabels(testLabels, 10)

	// normalize images
	imageNormalizer := utils.NewImageNormalizer(0, 255, 0, 1)
	normalizedImages := imageNormalizer.NormalizeImages(images) // sets the pixel value between 0 and 1
	normalizedTestImages := imageNormalizer.NormalizeImages(testImages)

	network := neuralObjects.NewNetwork([]int{len(images[0]), 80, 20, 15, len(labelArr[0])}, 0.5)

	trainConf := neuralObjects.TrainingConfigs{
		MaxEpochs:         20,
		BatchSize:         500,
		ValidationSetSize: 10000,
		Patience:          8,
		EvaluationConf: neuralObjects.EvaluationConfig{
			Method:        neuralObjects.ArgMaxAccuracy,
			Threshold:     0, // not relevant for argmax accuracy
			MaximizeScore: true,
		},
	}

	trainedNetwork, err := network.Train2(normalizedImages, labelArr, trainConf)

	if err != nil {
		fmt.Println(err)
	}

	argMaxAccuracy := evalutils.GetArgmaxAccuracy(normalizedTestImages, testLabelArr, &trainedNetwork)

	fmt.Println("Testing the network gave an accuracy of ", argMaxAccuracy)

	if storeNN {
		path := "data/networkMNIST.sgnn"
		storeObj := storage.SerializeNN_MNIST(&trainedNetwork)
		err = storage.SaveNetwork(storeObj, path)
		if err != nil {
			fmt.Println("Error storing the NN", err)
		}
	}

}

// This function reads the training data for the data set. hardcoded for now
func LoadMNISTTrainingData() ([]int, [][]int) {
	labels := fileutils.ReadLabels("datasets/train-labels.idx1-ubyte")
	images := fileutils.ReadImages("datasets/train-images.idx3-ubyte")

	return labels, images
}

// This function reads the test data for the data set. hardcoded for now
func LoadMNISTTestingData() ([]int, [][]int) {
	labels := fileutils.ReadLabels("datasets/t10k-labels.idx1-ubyte")
	images := fileutils.ReadImages("datasets/t10k-images.idx3-ubyte")

	return labels, images
}
