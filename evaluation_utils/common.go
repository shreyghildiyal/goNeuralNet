package evalutils

type EvalNetwork interface {
	GetResult(input []float64) []float64
}
