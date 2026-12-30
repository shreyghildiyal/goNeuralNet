package evalutils

import "github.com/shreyghildiyal/goNeuralNet/utils"

func GetArgmaxAccuracy(images, labels [][]float64, network EvalNetwork) float64 {

	confusionMatrix := GenerateConfusionMatrix(images, labels, network)

	correctPredictions := 0.0
	incorrectPredictions := 0.0

	for i := range confusionMatrix {
		for j := range confusionMatrix[i] {
			if i == j {
				correctPredictions += float64(confusionMatrix[i][j])
			} else {
				incorrectPredictions += float64(confusionMatrix[i][j])
			}
		}
	}

	return correctPredictions / (correctPredictions + incorrectPredictions)
}

func GenerateConfusionMatrix(images, labels [][]float64, network EvalNetwork) [][]int {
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
