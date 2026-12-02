# Run 3: why it has more `not-run` cells

Run 3 is on `main` at `5288d7b`, which includes #86. Runs 1 and 2 are on earlier builds. The frozen harness, corpus, thresholds and `zoo.py` are identical across all three runs.

Run 3 has 104 `not-run` cells where runs 1 and 2 had 79. The 25 extra cells are all warm legs:

- **22 cells that passed in run 2** (CPU 8, CUDA 8, TensorRT 6). Each loaded a passthrough artifact that ORT rejected, then ran the original model. #86 stops caching that artifact, so there is nothing to warm-run and the harness marks the leg `not-run`.
- **3 cells that were `unsupported`** (TensorRT 1, TensorRT-RTX 2) for the same reason.

Nothing else changed: the other 207 cells have the same status, selected provider, profiled providers and artifact use in runs 2 and 3. The bertsquad cells are unchanged from run 2.

The warm-leg gate does not treat `not-run` as a failure, so the gates still pass. That is why the pass count dropped from 70 to 48 without any gate failing. Adding a gate for warm legs that never ran needs a new freeze, and is not done here.
