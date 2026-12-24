package utils_test

import (
	"testing"

	"github.com/shreyghildiyal/goNeuralNet/utils"
)

func TestPermutatedIndices(t *testing.T) {

	arrLen := 50

	res := utils.PermutatedIndices(arrLen)

	if len(res) != arrLen {
		t.Errorf("Expected len %d, found %d", arrLen, len(res))
		// t.FailNow()
	}

	for i := 0; i < len(res); i++ {
		found := false
		for j := 0; j < len(res); j++ {
			if res[j] == i {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("Return array does not contain %d", i)
		}
	}

	res2 := utils.PermutatedIndices(arrLen)

	if len(res2) != arrLen {
		t.Errorf("Expected len %d, found %d", arrLen, len(res2))
		// t.FailNow()
	}

	equal := true
	for i := range res {
		if res[i] != res2[i] {
			equal = false
			break
		}
	}

	if equal {
		t.Error("The permutated indiaces are the same.they should not be")
	}
}
