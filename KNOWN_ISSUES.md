# Known Issues 

Tracking bugs, architectural gaps, and technical debt identified during codebase reviews.

---

## Correctness Bugs



### 3. Partial final mini-batch gradient scaling
- **Location:** `neuralObjects/network.go` (`Train2` / `runBatch`, lines 107–110, 150–170)
- **Details:** `runBatch` divides accumulated gradients by `float64(batchsize)` (line 168) even when the last batch of an epoch contains fewer than `batchsize` samples (`len(images) - startIndex < batchsize`).
- **Fix:** Divide by the actual number of samples processed in the batch.
- **Status:** Open

---

## Architecture & Design Gaps

### 4. Dummy trainable `NeuralLayer` used for the input layer
- **Location:** `neuralObjects/network.go` (`NewNetwork`, `forwardPass`, `backPropagate`), `storage/storage_utils.go` (`SerializeNN_MNIST`)
- **Details:** `NewNetwork` creates `layers[0]` as a `NeuralLayer` with `prevNodeCount = 1`, allocating unused weights, biases, and gradient buffers. `forwardPass` overwrites `layers[0].lastOutputs` directly and `backPropagate` / `runBatch` skip index `0`. `SerializeNN_MNIST` serializes this dummy layer into `.sgnn` files and reads `len(nn.GetInputLayer().GetBiases())` to determine feature count.
- **Fix:** Store `inputSize int` on `Network` (or treat `layers` strictly as weight-bearing layers) and update serialization accordingly.
- **Status:** Open

### 5. Hardcoded `FastSigmoid` activation & label range mismatch
- **Location:** `neuralObjects/network.go` (`NewNetwork`, line 60), `activation/functions.go` (lines 26–45), `utils/mathUtils.go`
- **Details:**
  - `NewNetwork` hardcodes `activation.FastSigmoid` (`x / (1 + |x|)`, range `(-1, 1)`) for every layer, whereas `utils.NormalizeLabels` produces `{0.0, 1.0}` one-hot targets.
  - `activation.FunctionType` declares `ReLU`, and `utils/mathUtils.go` defines separate `Sigmoid` and `RelU` helpers, but `activation.Activate` and `activation.Derivative` call `log.Fatalf` for any activation other than `FastSigmoid`.
- **Fix:** Support per-layer activation configuration in `NewNetwork`, implement `ReLU` and standard `Sigmoid` in `activation`, and remove duplicate functions from `utils/mathUtils.go`.
- **Status:** Open

### 6. Unwired evaluation methods in `Network.GetValidationScore`
- **Location:** `neuralObjects/network.go` (`EvaluationMethod`, `GetValidationScore`, lines 12–24, 139–148)
- **Details:** `EvaluationMethod` defines 9 metrics (`ArgMaxAccuracy`, `MicroF1`, `MacroF1`, `ExactMatch`, `HammingLoss`, `MAE`, `MSE`, `RMSE`, `R2`), but `GetValidationScore` only supports `ArgMaxAccuracy` even though `evalutils.MicroF1` is already implemented.
- **Status:** Open

### 7. Incomplete ARFF loader & fatal error handling in `fileUtils`
- **Location:** `fileUtils/loadData.go`
- **Details:**
  - `ReadArffFile` (lines 130–163) is an unfinished stub returning empty slices.
  - `ReadMNISTImages`, `ReadMNISTLabels`, and `ReadArffFile` call `panic` / `log.Fatal` on I/O errors instead of returning an `error`.
- **Status:** Open

### 8. MNIST-coupled serialization & missing dimension validation in `storage`
- **Location:** `storage/storage_utils.go`
- **Details:**
  - `SerializeNN_MNIST` hardcodes MNIST feature names (`pixel%d`) and output names (`0..9`).
  - `DeserializeNetwork` / `fromStoreLayer` does not verify that adjacent layers match (`layer[i].InputCount == layer[i-1].NodeCount`).
- **Status:** Open

---

## Performance, Configuration & Testing Gaps

### 9. Per-sample allocations and nested slice weights in `NeuralLayer`
- **Location:** `neuralObjects/layer.go` (`BackPropagate`, lines 60–90)
- **Details:** `BackPropagate` allocates `prevLayerErrors` and `nodeDeltas` on every training sample, and weights/gradients use `[][]float64` instead of flat contiguous `[]float64` buffers.
- **Status:** Open

### 10. Hardcoded entrypoint parameters & missing package tests
- **Location:** `main.go`, `neuralObjects/`, `evaluation_utils/`, `fileUtils/`, `storage/`
- **Details:**
  - `main.go` hardcodes `runType`, `storeNN`, architecture, and training hyperparameters with no CLI flags.
  - Only `activation/` and `utils/` currently have unit tests (`*_test.go`).
- **Status:** Open
