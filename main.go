package main

import (
	"fmt"
	"log"

	fileutils "github.com/shreyghildiyal/goNeuralNet/fileUtils"
	"github.com/shreyghildiyal/goNeuralNet/neuralObjects"
	"github.com/shreyghildiyal/goNeuralNet/utils"
	// "github.com/shreyghildiyal/goNeuralNet/neuralObjects"
)

func main() {
	fmt.Println("Hello World")

	// load training data
	labels, images := LoadTrainingData()
	testLabels, testImages := LoadTestingData()

	if len(labels) != len(images) {
		fmt.Println("Label and image counts dont match. labels", len(labels), "images", len(images))
		return
	}

	// fmt.Println("Labels", labels[:10])

	// normalize labels
	labelArr := utils.NormalizeLabels(labels, 10) // converts the labels into an array of ten float64 values. all except one are set to zero.
	testLabelArr := utils.NormalizeLabels(testLabels, 10)
	_ = testLabelArr
	// for i := 0; i < 10; i++ {
	// 	fmt.Println("LabelArr", i, labelArr[i])
	// }

	imageNormalizer := utils.NewImageNormalizer(0, 255, 0, 1)
	normalizedImages := imageNormalizer.NormalizeImages(images) // sets the pixel value between 0 and 1
	normalizedTestImages := imageNormalizer.NormalizeImages(testImages)
	_ = normalizedTestImages

	// diffImg := make([]float64, len(normalizedImages[0]))

	// for i := range normalizedImages[0] {
	// 	diffImg[i] = normalizedImages[0][i] - normalizedImages[1][i]
	// }

	// fmt.Println("IMageDIff", diffImg)

	log.Println("Number of labels", len(labels))
	log.Println("Number of images", len(images))

	network := neuralObjects.NewNetwork([]int{len(images[0]), 80, 20, 15, len(labelArr[0])}, 0.5)

	trainConf := neuralObjects.TrainingConfigs{
		MaxEpochs:         10,
		BatchSize:         500,
		ValidationSetSize: 10000,
		Patience:          8,
	}

	fmt.Println("test data high level", len(normalizedTestImages), len(testLabelArr))

	trainedNetwork, err := network.Train2(normalizedImages, labelArr, trainConf)

	if err != nil {
		fmt.Println(err)
	}

	matches := 0.0

	for i, img := range normalizedTestImages {
		res := trainedNetwork.GetResult(img)
		testLabel := utils.MaxIndex(testLabelArr[i])
		predicted := utils.MaxIndex(res)
		if testLabel == predicted {
			matches++
		}
	}
	fmt.Println("Total matches", matches)

	fmt.Println("Testing the network gave an accuracy of ", matches/float64(len(normalizedTestImages)))

}

// This function reads the training data for the data set. hardcoded for now
func LoadTrainingData() ([]int, [][]int) {
	labels := fileutils.ReadLabels("datasets/train-labels.idx1-ubyte")
	images := fileutils.ReadImages("datasets/train-images.idx3-ubyte")

	return labels, images
}

// This function reads the test data for the data set. hardcoded for now
func LoadTestingData() ([]int, [][]int) {
	labels := fileutils.ReadLabels("datasets/t10k-labels.idx1-ubyte")
	images := fileutils.ReadImages("datasets/t10k-images.idx3-ubyte")

	return labels, images
}
