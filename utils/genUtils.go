package utils

import "golang.org/x/exp/constraints"

func MaxIndex(slice []float64) int {
	bestIndex := 0

	for i, val := range slice {
		if val > slice[bestIndex] {
			bestIndex = i
		}
	}
	return bestIndex
}

func Copy2DArray[N constraints.Float | constraints.Integer](arr [][]N) [][]N {
	newArr := make([][]N, len(arr))

	for i, row := range arr {
		newArr[i] = make([]N, len(row))
		copy(newArr[i], row)
	}
	return newArr
}
