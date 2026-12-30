package evalutils

func MicroF1(images, labels [][]float64, network EvalNetwork, activationThreshold float64) float64 {

	_, tp, fp, fn := GetPredictionMatches(images, labels, network, activationThreshold)

	f1 := float64(2*tp) / float64(2*tp+fp+fn)

	return f1
}

func Precision(images, labels [][]float64, network EvalNetwork, activationThreshold float64) float64 {

	_, tp, fp, _ := GetPredictionMatches(images, labels, network, activationThreshold)

	if (tp + fp) == 0 {
		return 0
	}

	precision := float64(tp) / float64(tp+fp)
	return precision

}

func Recall(images, labels [][]float64, network EvalNetwork, activationThreshold float64) float64 {

	_, tp, _, fn := GetPredictionMatches(images, labels, network, activationThreshold)

	if (tp + fn) == 0 {
		return 0
	}
	recall := float64(tp) / float64(tp+fn)
	return recall

}
