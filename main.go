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

	if len(labels) != len(images) {
		fmt.Println("Label and image counts dont match. labels", len(labels), "images", len(images))
		return
	}

	fmt.Println("Labels", labels[:10])

	// normalize labels
	labelArr := utils.NormalizeLabels(labels, 10) // converts the labels into an array of ten float64 values. all except one are set to zero.
	// for i := 0; i < 10; i++ {
	// 	fmt.Println("LabelArr", i, labelArr[i])
	// }

	imageNormalizer := utils.NewImageNormalizer(0, 255, 0, 1)
	normalizedImages := imageNormalizer.NormalizeImages(images) // sets the pixel value between 0 and 1

	// diffImg := make([]float64, len(normalizedImages[0]))

	// for i := range normalizedImages[0] {
	// 	diffImg[i] = normalizedImages[0][i] - normalizedImages[1][i]
	// }

	// fmt.Println("IMageDIff", diffImg)

	log.Println("Number of labels", len(labels))
	log.Println("Number of images", len(images))

	network := neuralObjects.NewNetwork([]int{len(images[0]), 8, 8, 8, len(labelArr[0])}, 0.2)

	// fmt.Println("dipstick to check if training does something or not. Pretraining output", network.GetResult(normalizedImages[1]))

	network.Train(normalizedImages, labelArr, 5, 200)

	fmt.Println("dipstick to check if training does something or not. Posttrainng output", network.GetResult(normalizedImages[1]))

	outputDiff := make([]float64, 10)
	out1 := network.GetResult(normalizedImages[10])
	out2 := network.GetResult(normalizedImages[0])

	for i := range outputDiff {
		outputDiff[i] = out1[i] - out2[i]
	}

	fmt.Println("output diff for images", outputDiff)
	// dipstick test

	// for i := 0; i < 20; i++ {
	// 	res := network.GetResult(normalizedImages[i])
	// 	fmt.Println("answer: ", utils.MaxIndex(res), "actual", labels[i])
	// }

	// dummy dipstick check to see if we see matches.
	predictionCounts := make([]int, 10)

	for _, img := range normalizedImages {
		res := network.GetResult(img)
		prediction := utils.MaxIndex(res)
		predictionCounts[prediction]++
	}

	for i, count := range predictionCounts {
		fmt.Printf("Digit %d: %d predictions\n", i, count)
	}

	// break the training data

	network.GetOuputLayer().PrintBiases()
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
