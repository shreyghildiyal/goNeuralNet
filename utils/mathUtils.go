package utils

import (
	"math"
	"math/rand"
)

func Sigmoid(x float64) float64 {
	return 1 / (1 + math.Exp(-x))
}

func RelU(x float64) float64 {
	if x <= 0 {
		return 0
	} else {
		return x
	}
}

/*
Create an array of scrambled indices for an array of len arrLen. This output array can then be used to create a new scrambled array of the main data.
*/
func PermutatedIndices(arrLen int) []int {

	res := make([]int, arrLen)
	for i := range res {
		res[i] = i
	}

	for lastIndex := len(res) - 1; lastIndex > 0; lastIndex-- {
		i := rand.Int() % (lastIndex + 1)
		res[i], res[lastIndex] = res[lastIndex], res[i]
	}

	return res
}
