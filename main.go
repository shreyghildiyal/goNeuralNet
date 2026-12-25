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

	matches = 0

	for i, img := range normalizedTestImages {
		res := network.GetResult(img)
		testLabel := utils.MaxIndex(testLabelArr[i])
		predicted := utils.MaxIndex(res)
		if testLabel == predicted {
			matches++
		}
	}
	fmt.Println("Total matches", matches)

	fmt.Println("Testing the network gave an accuracy of ", matches/float64(len(normalizedTestImages)))

	// fmt.Println("dipstick to check if training does something or not. Pretraining output", network.GetResult(normalizedImages[1]))

	// preTestImgId1 := 1
	// preTestImgId2 := 20

	// fmt.Println("pre training getting the layer outputs of non input layers")

	// printInnerLayers(network, normalizedImages, preTestImgId1, labels)
	// printInnerLayers(network, normalizedImages, preTestImgId2, labels)

	// for i := 0; i < 50; i++ {
	// 	fmt.Println("Epoch", i)
	// 	epochStart := time.Now()
	// 	network.Train(normalizedImages, labelArr, 1, 200)
	// 	epochEnd := time.Now()

	// 	fmt.Println("epoch", i, "training time ", epochEnd.Sub(epochStart).Milliseconds(), "miliseconds")

	// 	matrixStart := time.Now()
	// 	predictionMatrix := make([][]int, 10)
	// 	for j := range predictionMatrix {
	// 		predictionMatrix[j] = make([]int, 10)

	// 	}

	// 	// outputSums := make([]float64, 10)
	// 	correctPredictions := 0
	// 	for j, img := range normalizedTestImages {
	// 		res := network.GetResult(img)
	// 		lable := testLabelArr[j]
	// 		resIndex := indexOfMax(res)
	// 		labelIndex := indexOfMax(lable)
	// 		predictionMatrix[resIndex][labelIndex]++
	// 		if resIndex == labelIndex {
	// 			correctPredictions++
	// 		}
	// 		// for j, value := range res {
	// 		// 	outputSums[j] += value
	// 		// }
	// 	}

	// 	fmt.Println("Accuracy", i, correctPredictions, len(normalizedTestImages))

	// 	fmt.Println("prediction matrix", predictionMatrix)
	// 	matrixEnd := time.Now()

	// 	fmt.Println("epoch", i, "matrix time ", matrixEnd.Sub(matrixStart).Milliseconds(), "miliseconds")
	// }

	// fmt.Println("outputSums", outputSums)

	// fmt.Println("dipstick to check if training does something or not. Posttrainng output", network.GetResult(normalizedImages[1]), "expected label", labels[1])

	// outputDiff := make([]float64, 10)
	// out1 := network.GetResult(normalizedImages[10])
	// out2 := network.GetResult(normalizedImages[0])

	// for i := range outputDiff {
	// 	outputDiff[i] = out1[i] - out2[i]
	// }

	// fmt.Println("output diff for images", outputDiff)
	// dipstick test

	// testImgId1 := 1
	// testImgId2 := 20
	// _ = testImgId2
	// fmt.Println("post training getting the layer outputs of non input layers")

	// printInnerLayers(network, normalizedImages, testImgId1, labels)
	// printInnerLayers(network, normalizedImages, testImgId2, labels)
	// for i :=

	// for i := 0; i < 20; i++ {
	// 	res := network.GetResult(normalizedImages[i])
	// 	fmt.Println("answer: ", utils.MaxIndex(res), "actual", labels[i])
	// }

	// dummy dipstick check to see if we see matches.
	// predictionCounts := make([]int, 10)

	// for _, img := range normalizedImages {
	// 	res := network.GetResult(img)
	// 	prediction := utils.MaxIndex(res)
	// 	predictionCounts[prediction]++
	// }

	// for i, count := range predictionCounts {
	// 	fmt.Printf("Digit %d: %d predictions\n", i, count)
	// }

	// predictionMatrix := make([][]int, 10)
	// for i := range predictionMatrix {
	// 	predictionMatrix[i] = make([]int, 10)
	// 	for j := range predictionMatrix[i] {
	// 		predictionMatrix[i][j] = 0
	// 	}
	// }

	// // outputSums := make([]float64, 10)

	// for i, img := range normalizedImages {
	// 	res := network.GetResult(img)
	// 	lable := labelArr[i]
	// 	resIndex := indexOfMax(res)
	// 	labelIndex := indexOfMax(lable)
	// 	predictionMatrix[resIndex][labelIndex]++
	// 	// for j, value := range res {
	// 	// 	outputSums[j] += value
	// 	// }
	// }

	// fmt.Println("prediction matrix", predictionMatrix)
	// fmt.Println("outputSums", outputSums)

	// break the training data

	// network.GetOuputLayer().PrintBiases()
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
