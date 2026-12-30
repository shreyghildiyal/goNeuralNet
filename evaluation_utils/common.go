package evalutils

type EvalNetwork interface {
	GetResult(input []float64) []float64
}

func GetPredictionMatches(images, labels [][]float64, network EvalNetwork, activationThreshold float64) (tn uint16, tp uint16, fp uint16, fn uint16) {
	tn = 0
	tp = 0
	fp = 0
	fn = 0

	for i, img := range images {
		expectedLabels := labels[i]
		predictedLabels := network.GetResult(img)

		for j := range expectedLabels {
			shouldBeActive := expectedLabels[j] > activationThreshold
			isActive := predictedLabels[j] > activationThreshold

			if isActive {
				if shouldBeActive {
					tp += 1
				} else {
					fp += 1
				}
			} else {
				if shouldBeActive {
					fn += 1
				} else {
					tn += 1
				}
			}
		}

	}

	return
}
