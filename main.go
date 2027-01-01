package main

import (
	"fmt"
	"strings"

	evalutils "github.com/shreyghildiyal/goNeuralNet/evaluation_utils"
	fileutils "github.com/shreyghildiyal/goNeuralNet/fileUtils"
	"github.com/shreyghildiyal/goNeuralNet/neuralObjects"
	"github.com/shreyghildiyal/goNeuralNet/storage"
	"github.com/shreyghildiyal/goNeuralNet/utils"
	// "github.com/shreyghildiyal/goNeuralNet/neuralObjects"
)

func main() {
	fmt.Println("Hello World")

	runType := "MNIST"

	if strings.Compare(runType, "MNIST") == 0 {
		RunMNISTTraining(false)
	} else if strings.Compare(runType, "Yeast") == 0 {

	}

}

func RunYeastTraining(storeNN bool) {
	// labels, images := LoadYeastTrainingData()
	// testLabels, testImages := LoadYeastTestingData()
}

func RunMNISTTraining(storeNN bool) {

	labels := fileutils.ReadMNISTLabels("datasets/train-labels.idx1-ubyte")
	images := fileutils.ReadMNISTImages("datasets/train-images.idx3-ubyte")
	testLabels := fileutils.ReadMNISTLabels("datasets/t10k-labels.idx1-ubyte")
	testImages := fileutils.ReadMNISTImages("datasets/t10k-images.idx3-ubyte")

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
