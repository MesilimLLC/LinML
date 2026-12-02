# Model-zoo verification

Phases 1–3 of [MesilimLLC/LinML#73](https://github.com/MesilimLLC/LinML/issues/73): a pinned corpus of real ONNX models, a harness that runs them through the shipped CLI, and pre-registered gates that turn the results into a pass/fail verdict.

> **Status: frozen at `25e58d6` (2026-12-01).** `corpus.json`, `thresholds.json` and `zoo.py` are pinned in `freeze.json`. Three measured runs are recorded in [`docs/compatibility.md`](../../docs/compatibility.md#measured-model-zoo-runs). Editing a pinned file un-freezes the program (see [Freezing](#freezing)).

A green fixture suite is a contract claim; a green model zoo is a field claim. This directory gathers evidence for the second. It is not a benchmark and it does not distribute models.

## Files

| File | Role |
| --- | --- |
| `corpus.json` | Models at pinned revisions with SHA-256, size, license basis, exporter, coverage axes and input bindings. Also lists known coverage gaps. |
| `thresholds.json` | The provider list, repetition count and the six RFC gates in machine-readable form. |
| `zoo.py` | Harness: `admit`, `run`, `gate`, `freeze`. Python 3.10+, standard library only. |
| `tests/` | Unit and end-to-end tests against a scriptable fake `linml` (`pytest verification/model-zoo/tests`). |
| `freeze.json` | Pins the hashes of the three files above (frozen 2026-12-01 by a maintainer). |

## Corpus

| Model | Coverage it adds |
| --- | --- |
| `mobilenetv2-7` | Opset-7 floor (the oldest ORT accepts), depthwise-separable CNN |
| `resnet50-v1-12` | Float reference for the QDQ pair: same architecture |
| `resnet50-v1-12-qdq` | Static QDQ int8 |
| `all-minilm-l6-v2` | Small transformer, dynamic batch and sequence, int64 inputs |
| `all-minilm-l6-v2-quantized` | Dynamic QOperator int8 (`MatMulInteger`) |
| `convnext-tiny-opset18` | Current-generation opset (18) and `LayerNormalization`, on a modern CNN |
| `yolov4` | Detection topology, NHWC input, ~250 MB, tf2onnx exporter |
| `bertsquad-12` | ~436 MB graph, colon-suffixed TensorFlow tensor names |

Known gaps (also recorded in `corpus.json`): no control-flow model and no KV-cache decoder. Opset 17+ is covered by `convnext-tiny-opset18` (admission observed opset 18).

Weights are never committed. `admit` downloads each model into a store outside the repo (`$LINML_ZOO_STORE`, default `~/.cache/linml-zoo/models`) and refuses any file whose size or SHA-256 differs from the manifest.

## Running

```bash
cd verification/model-zoo

# 1. Fetch, verify and admission-check (records the opset and input shapes linml inspect reports)
python3 zoo.py admit --linml "$(command -v linml)" --out ~/zoo-admission.json

# 2. Execute the matrix into a fresh directory
python3 zoo.py run --linml "$(command -v linml)" --out ~/zoo-results/$(date +%F)

# 3. Evaluate the gates (optionally with a triage file)
python3 zoo.py gate ~/zoo-results/2026-12-01 --triage triage.json
```

`--only <ids>` and `--providers cpu,cuda` narrow a run for rehearsal.

## What a run does

For each model the harness generates deterministic, seeded inputs from `linml inspect` (dynamic dims bound from `inputs.dims`, then `defaultDim`). It then records these cells:

| Cell | Command | Cache state |
| --- | --- | --- |
| `<model>/auto/run-auto` | `run --profile --json` (no `--provider`) | cold |
| `<model>/<p>/run-cold` | `run --provider p --require-provider --profile --json` | cold, after `linml cache clear` |
| `<model>/<p>/compile-strict` | `compile --provider p --json` | — |
| `<model>/<p>/compile-partial` | `compile --provider p --allow-partial --json`, only if strict did not compile | — |
| `<model>/<p>/run-warm` | same as run-cold, only if a compile leg produced an artifact | warm |

- **Isolation.** Every invocation is a child process in its own process group, with the model's `timeoutSeconds`. A segfault becomes a `crash` record and a hang becomes a `timeout` record; neither stops the run.
- **Cache roots.** Each (model, provider) pair gets its own `XDG_CACHE_HOME` under the results directory, so cold is really cold and the operator's `~/.cache/linml` is never cleared. Vendored plugins are still found, because plugin discovery uses `~/.cache/linml` directly.
- **Planned cells.** `plan.json` is written before anything executes. Every planned cell ends with a record whose status is one of: `pass`, `fail`, `skip` (only when LinML's own error line says the provider cannot run on this host: "on this host", "not vendored", or a plugin library that failed to register; exit code 3 alone, and any forwarded exception text, never make a skip), `unsupported` (LinML's "claimed none of the model's nodes" run error, emitted by `EpGraphAssignment.cs`), `timeout`, `crash`, `flaky`, `not-run` (with a reason), or `harness-error` (the CLI could not be launched, or a cache probe failed; never a provider verdict). Results directories without a boolean `env.json` `rehearsal` field are refused by `gate`.
- **Environment.** `env.json` captures the host, GPU and driver, `linml --version`, `providers list`, the repo SHA and dirty flag, and the freeze state.

## Gates

`zoo.py gate` evaluates the RFC's Phase 3 rules against the records:

| Gate | Violation |
| --- | --- |
| Harness survivability | A planned cell has no record, or any record is `harness-error`. |
| Verdict truthfulness | A strict compile produced an artifact but the warm run did not pass; or a strict compile failed although the cold run placed every kernel on the provider. |
| Placement honesty | A strict compile reported `compiled`, but the warm run placed any kernel on CPU (non-CPU providers). |
| Selection correctness | The zero-config run failed while an explicit run passed; zero-config rejected a provider whose explicit run passed; or zero-config selected an accelerator that then ran no profiled kernel, or recorded no placements at all. |
| No silent degradation | A `--require-provider` run exited 0 but selected another provider, recorded a fallback, or (non-CPU) ran no profiled kernel on the provider it reports as selected. A non-CPU run with no profiled placements at all is also a violation: missing evidence never passes. |
| Failure classification | A failing cell or a gate violation has no triage class; an `unknown` class has no justification; or more than 10% of items are `unknown`. |

Compile outcomes are three-way. `success` with `unsupported` is a passthrough artifact with nothing compiled, and never counts as compiled. Placement counts are ORT profile kernel events, not graph nodes. Fusions and TensorRT partitions collapse nodes, so no gate compares them to the graph's node count.

### Triage file

```json
{
  "entries": {
    "yolov4/trt-rtx/run-cold": { "class": "ort-ep-limitation", "evidence": "https://github.com/microsoft/onnxruntime/issues/..." },
    "gate:placementHonesty:resnet50-v1-12/cuda": { "class": "ort-ep-limitation", "reclassify": true, "evidence": "Shape subgraph is CPU-assigned by ORT's partitioner; see ..." },
    "bertsquad-12/openvino/compile-strict": { "class": "unknown", "justification": "..." }
  }
}
```

Classes: `linml-defect`, `ort-ep-limitation`, `model-defect`, `unknown`. A gate violation is waived only by `reclassify: true` plus non-empty `evidence`.

## Known observability limits

- **Warm artifact use.** `linml run` logs "Session created from AOT-compiled artifact" at Information, below the CLI's Warning threshold. So a warm run that used the artifact looks the same as one that silently fell back. Only a *rejected* artifact (a Warning) is visible. Cells record `artifactUse: rejected | not-observable`. This is a candidate first LinML finding: the harness cannot prove cache honesty until `run --json` reports artifact use.
- **Placement without profiling.** Placement comes from `--profile` node placements. A passing non-CPU run with none is a `noSilentDegradation` (or, for zero-config, `selectionCorrectness`) violation, not a pass; triage can waive it only with evidence.
- **Repetitions.** With `repetitions` above 1, every repetition must agree on status, selected provider, which EPs ran kernels, and the fallback chain; otherwise the cell is `flaky`. All repetition verdicts are kept in the cell.
- **Measured re-gating.** A run copies `thresholds.json` into its results directory. Measured results are gated only against that snapshot, and only while it matches the freeze hash in `env.json`; rehearsal results can be re-gated against the current thresholds.

## Freezing

Freezing pins the program before the first measured run:

```bash
python3 zoo.py freeze --by "<maintainer>"
python3 zoo.py run --measured ...
```

`--measured` is refused unless `freeze.json` exists and its hashes still match `corpus.json`, `thresholds.json` and `zoo.py`. Editing any of them un-freezes the program, and later runs go back to being labeled rehearsal. Results gathered before freeze stay rehearsal data, as the RFC requires.
