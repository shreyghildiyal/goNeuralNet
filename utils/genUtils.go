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

/*
	This is intended to use the scrabled indices from indicesArr to actually scramble the items in the arr and return the results.
	The result will have same number of elements as indicesArr.
	This doesnt do a deepcopy for each row, so there is a use case for editing the entries of the result, it can have unintended consequences
*/
func GetSliceForIndices[N constraints.Float | constraints.Integer](arr [][]N, indicesArr []int) [][]N {

	newSlice := make([][]N, len(indicesArr))

	for i := range newSlice {
		newSlice[i] = arr[indicesArr[i]]
	}

	return newSlice
}
