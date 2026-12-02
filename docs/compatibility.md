# LinML Compatibility Report

> **Status:** Current as of 2026-10-11. All gates complete; EPs verified per table below.

## Supported Environments

| Component | Version | Status |
|-----------|---------|--------|
| OS | Ubuntu 26.04.1 LTS (WSL2) | Target |
| Architecture | x64 (amd64) | Required |
| glibc | 2.43 | Verified |
| .NET SDK | 10.0.401 | Pinned |
| .NET Runtime | 10.0.x | Required on target |
| ONNX Runtime | 1.32.0 | Pinned |
| CUDA Driver | 617.42 (CUDA 13.4) | Verified in WSL2 |
| CUDA Toolkit | 12.9, 13.3 | Available in WSL2 |
| GPU | NVIDIA GeForce RTX 5070 (Blackwell, sm_120, 12GB) | Verified |

**TensorRT-RTX on aarch64.** NVIDIA's TensorRT-RTX 1.6 supports Ubuntu 24.04 SBSA
(Linux aarch64) with CUDA 13.4, gcc 11.4, and compute capabilities 7.5, 8.6, 8.9,
12.0 and 12.13. LinML pins the same EP version as on x64 (0.5.0, TensorRT-RTX 1.7.1) for `manylinux_2_35_aarch64`
(glibc 2.35 or newer), selected automatically on aarch64 hosts. The aarch64 build is
not yet verified on aarch64 hardware with an NVIDIA GPU. QNN on aarch64 is verified separately (see provider table).

## Execution Providers

| Provider | Status | Evidence |
|----------|--------|----------|
| CPUExecutionProvider | ✅ Verified (Gate C) | `evidence/cpu-run.json`, `CpuInference_ReturnsExpectedOutput` |
| CUDAExecutionProvider | ✅ Verified (Gate D, RTX 5070) | `evidence/cuda-run.json`, ORT profile shows `MatMul_0/MatMulAddFusion` on `CUDAExecutionProvider` |
| TensorrtExecutionProvider | ✅ Verified (RTX 5070) | `evidence/trt-run.json`, `evidence/trt-mnist-run.json` — exact logits, TRTKernel placement; TF32 default, use `trt:trt_engine_cache_*` for repeated runs |
| NvTensorRTRTXExecutionProvider | ✅ Verified (native Linux, RTX 4090 Daytona) | TrtRtxInferenceTests 3/3; **WSL2 needs an opt-in patched build** — the stock wheel registers but exposes zero devices (virtual PCI vendor 0x1414 + bus-id mismatch, root-caused in `evidence/trt-rtx-wsl2-block.md`; upstream issue [#13](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/issues/13), fix in PR [#12](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/pull/12)). `bash scripts/fetch-ep-plugins.sh trt-rtx-wsl2` installs the LinML-hosted patched EP (release `ep-trt-rtx-wsl2-0.4.0-wsl2p2`, built by `scripts/build-trt-rtx-ep-docker.sh`; `scripts/build-trt-rtx-custom.sh` builds one locally, two tiers — `local` upstream `main` + enumeration patch, `upstream` PR head incl. per-GPU registration `6777daf`); `env-gpu-deps.sh` then prefers it, and `TRT_RTX_CUSTOM_EP` overrides everything. The default `trt-rtx` pin is unchanged |
| OpenVINOExecutionProvider | ✅ Verified (plugin EP 1.6.1, Intel Xeon) | MNIST argmax=8, no fallback; `onnxruntime-ep-openvino` wheel |
| MIGraphXExecutionProvider | ✅ Verified (Daytona MI355X gfx950) | `evidence/migraphx-run.json`, MGXKernel on MIGraphXExecutionProvider, exact logits |
| QNNExecutionProvider | ✅ Verified (Qualcomm Dragonwing, QCS-class, Hexagon NPU) | 2026-11-29, Qualcomm Device Cloud session: QNN 2.6.0 vendored through the catalog on real aarch64 (Qualcomm Linux 1.6, Yocto userland); tiny conv model executes with correct output [11, 22, 13, 24, 15, 26] matching the CPU reference; rpcmem_init/libxdsprpc fastrpc messages confirm DSP engagement. Requires ADSP_LIBRARY_PATH pointing at the vendored plugin directory; LinML sets it at registration time when unset. One FullyConnected op falls back to CPU inside the graph (HTP validation error 3110), which is normal QNN partitioning, not a defect |

## AOT Compile Verification

`linml probe` verifies each provider on two legs: the inference leg (fixture model
executes with correct output) and the compile leg (`linml compile` against the same
fixture). Verdicts are cached per fingerprint `(provider, OS/arch, ORT version, EP
build identity, driver version)`; use `--no-cache` to re-probe after changing the
environment, and `--json` for machine-readable rows with `compileStatus` /
`compileDetail` fields. Compile-leg verdicts:

| Verdict | Meaning |
|---------|---------|
| `pass` | EPContext artifact produced; lands in the shared ep-context cache, so the compile warms the cache for later `linml run` calls |
| `unsupported` | the EP compiled nothing (cpu, cuda, trt built-in have no compile API); a capability fact, not a failure. No artifact is written, with or without `--allow-partial` |
| `fail` | compile was attempted on an applicable provider and broke |
| `skip` | the provider is not applicable on this host, so compile was not attempted |

Probe exits non-zero when any applicable provider fails either leg.

The probe fixture is a contract check. Field verification over real models (opset
spread, QDQ and QOperator quantization, dynamic shapes, large graphs) lives in
[`verification/model-zoo/`](../verification/model-zoo/README.md): a pinned corpus, a
child-isolated matrix harness over `run` / `compile` / `cache`, and pre-registered gates
([#73](https://github.com/MesilimLLC/LinML/issues/73)). The program was frozen on 2026-12-01, and
its measured runs are summarised below.

### Measured model-zoo runs

Three counted runs on the reference host (RTX 5070, WSL2 Ubuntu 26.04, ORT 1.32), all against the
frozen harness `25e58d6`, eight corpus models, and the six pre-registered gates. Each run has a
results directory on that host; they are not committed.

| Run | `linml` build | Cells (pass / fail / unsupported / skip / not-run) | Gate |
| --- | --- | --- | --- |
| 1 | `8c25263`, merge of `main` `2a697b9` into the model-zoo branch (no source differences) | 61 / 14 / 54 / 24 / 79 | **Fail**: `verdictTruthfulness` on `bertsquad-12/trt-rtx`, caused by an output-extraction `NullReferenceException` for int64 outputs ([#85](https://github.com/MesilimLLC/LinML/pull/85)) |
| 2 | `dd7ecca`, #85 branch before merge | 70 / 5 / 54 / 24 / 79 | **Pass**, with the five remaining failures classified as `ort-ep-limitation` |
| 3 | `5288d7b`, `main` with #81 to #86 merged | 48 / 5 / 51 / 24 / 104 | **Pass**, same five failures classified |

What changed between runs 2 and 3 is the compile fix in [#86](https://github.com/MesilimLLC/LinML/pull/86). `compile --allow-partial` no longer caches an artifact when no `EPContext` node was produced. The 22 warm legs that passed in run 2 after a rejected passthrough artifact fell back to the original model are now `not-run`, and three `unsupported` warm legs became `not-run` for the same reason. Run 3 has fewer passing cells because it no longer counts those warm runs.

The result is:

- **Bertsquad-12** (int64 output) passes on CPU, CUDA, TensorRT and TensorRT-RTX from run 2 onwards.
- **Quantized all-MiniLM-L6-v2 on TensorRT** fails: ORT's TensorRT EP says the tensor "has no shape specified". Shape inference removes that error, but TensorRT then claims none of the 458 nodes.
- **Quantized all-MiniLM-L6-v2 and QDQ ResNet-50 on TensorRT-RTX** fail in the TensorRT-RTX parser (`MatMulInteger`, `DynamicQuantizeLinear`, `Cast`).
- **TensorRT-RTX warm legs** (6) reported no artifact rejection. Whether the artifact was used is not observable, because `run --json` does not report it.

Limits to keep in mind:

- Three gates check warm legs. `verdictTruthfulness` requires a passing warm run when strict compilation produced an artifact; `placementHonesty` rejects CPU kernel placement in compiled warm runs on non-CPU providers; and `noSilentDegradation` requires successful warm runs to show requested-provider selection, no provider fallback and actual provider placement. No gate observes cached-artifact use, so a warm run that silently falls back to the original model can still pass. A warm leg without an artifact is `not-run`; that violates `verdictTruthfulness` only when strict compilation reported `compiled`. Adding an artifact-use rule means a new freeze.
- No control-flow model and no KV-cache decoder are in the corpus.
- QNN (arm64 only), OpenVINO (no EP devices) and MIGraphX (runtime library not loadable) were skipped on this host.

### Compile evidence matrix (reference host: RTX 5070, WSL2, ORT 1.32, 2026-11-29)

| Provider | Inference leg | Compile leg | Notes |
|----------|---------------|-------------|-------|
| CPUExecutionProvider | pass | unsupported | no compile API by design |
| CUDAExecutionProvider | pass | unsupported | no compile API by design |
| NvTensorRTRTXExecutionProvider | pass | **pass** | 403 ms compile of the fixture; artifact loads through the cache-aware session factory |
| QNNExecutionProvider | verified on Hexagon NPU (table above) | **unverified** | requires a Device Cloud or local aarch64 re-run of `linml probe`; the plugin EP implements the compile API (QNN context binary generation is its standard NPU deployment path) |
| OpenVINOExecutionProvider | verified on Intel Xeon (table above) | **unverified** | requires Intel hardware; on this AMD host the plugin registers but exposes zero EP devices |
| MIGraphXExecutionProvider | verified on MI355X (table above) | **unverified** | requires the ROCm host; on this host the plugin .so fails to load (`libmigraphx_c.so.3` absent without ROCm) |

To close the unverified rows, run `linml probe --no-cache` on the target hardware
and record the JSON rows here. QNN in particular is the open NPU compile item: its
inference leg is already proven on Hexagon, but the EPContext compile path (the
artifact `linml compile` produces) has not been exercised on any platform.

## Known Limitations

- **Publish size 306 MB (was 511 MB):** `linux-x64` framework-dependent publish.
  Breakdown: `libonnxruntime_providers_cuda.so` 271 MB, `libonnxruntime.so`
  32 MB, managed + deps ~3 MB. The ORT Gpu meta-package also packs Windows
  native DLLs (~206 MB) that flow into Linux publish as content; the CLI
  project strips them post-publish (`RemoveWindowsOrtBinaries` target, Opp 6).
  Remaining bulk is the CUDA EP itself — a CPU-only flavor would be ~35 MB
  (29 MB CPU native lib, measured in Gate D, + managed) but is not needed
  for correctness (the Gpu package runs CPU fine).
- **CUDA 13.0 build is the default; 12.x is the fallback:** ORT 1.31.0 Gpu
  ships a CUDA 13.0 build (cuDNN 9.x) that works with CUDA 13.x drivers via
  minor-version compatibility (proven on driver 617.42 / CUDA 13.4). Hosts
  with CUDA 12.x-only drivers need the CUDA 12.x variant of the same package
  (swap the `Microsoft.ML.OnnxRuntime.Gpu` build; requires CUDA 12.8+ for
  RTX 5070). Not tested — no 12.x-only host available.
- **Bare metal untested:** all Linux evidence is WSL2 with GPU passthrough;
  driver behavior and cold-start timing may differ on bare metal.

- **CUDA cold start, corrected:** ORT 1.31 ships **precompiled sm_120 cubins
  (317, zero PTX)** — ORT's own kernels need no JIT. The ~16s first-touch cost
  is **cuBLAS/cuDNN JIT-compiling for sm_120** (proven: `CUDA_CACHE_DISABLE=1`
  → 19.7s wall / 16.5s inference vs 2.6s / 0.36s cached). The driver cache
  (`~/.nv/ComputeCache`, 1.1 GB here) **does work across processes** —
  the earlier "every call pays full cost" claim was wrong; it held only
  because each measurement run was compared against a cold cache. Steady
  per-process floor is ~2.6s wall (CLR + 300 MB native load + CUDA context
  creation; CPU-only is ~1.0s), none of which is cacheable. First-ever run
  on a machine pays ~16s JIT once, then ~2.6s per invocation.
- **TensorRT rebuilds engines every run (~44s) unless cached:** without
  `trt_engine_cache_enable`, each CLI invocation pays a full engine build
  (MNIST: 44s wall vs 0.09s inference). With
  `--ep-option trt:trt_engine_cache_enable=1 --ep-option
  trt:trt_engine_cache_path=<dir>`, the second run loads the cached
  `*_sm120.engine` in ~5.7s wall. Always enable the engine cache for
  repeated TRT runs; cache files are GPU-arch-specific.
- **TensorRT partitioning is capped at 100 iterations (LinML default):** ORT's
  TensorRT EP re-parses a graph around every node the TensorRT parser rejects,
  up to `trt_max_partition_iterations` times (ORT default 1000). On graphs it
  keeps rejecting, such as dynamic-int8 transformers with `MatMulInteger`, that
  search ran past 15 minutes on one CPU core with the GPU idle and memory
  climbing. LinML sets 100, so such a model fails in seconds with ORT's own
  reason, or falls back, instead of hanging. Override with
  `--ep-option trt:trt_max_partition_iterations=<n>`; setting
  `ORT_TENSORRT_MAX_PARTITION_ITERATIONS` also suppresses LinML's default.

- **WSL2 only:** Tested in WSL2, not bare-metal Linux. Performance may differ.
- **x64 only:** No ARM64 support in MVP.
- **Ubuntu 26.04:** Other distros not tested.
- **CUDA 13.x:** Older CUDA drivers not tested.
- **cuDNN required for CUDA Conv ops:** `CUDAExecutionProvider` runs Gemm-only
  models without cuDNN, but Conv (and similar) kernels fail at run time with
  `dlopen failed for libcudnn.so` when cuDNN 9.x is absent. Proven by MNIST
  (Opp 1): CPU always works; CUDA Conv needs `libcudnn.so` visible via
  system install or `LD_LIBRARY_PATH`. Provider listed ≠ model runnable.
- **OpenVINO on non-Intel CPUs:** the plugin EP registers but exposes **zero EP
  devices** on an AMD Ryzen 7 5700X3D (OpenVINO's own runtime does enumerate the
  CPU); `linml setup` therefore recommends it only on Intel hardware.
- **OpenVINO EP (Intel CPU/GPU/NPU):** Use Intel's standalone plugin EP,
  `onnxruntime-ep-openvino` **1.6.1**, vendored by `scripts/fetch-ep-plugins.sh`
  and registered by `scripts/env-gpu-deps.sh`. It uses only the stable plugin
  EP API, so it loads into the ORT LinML ships: MNIST runs on
  `OpenVINOExecutionProvider` with no fallback (argmax=8, Intel Xeon CPU,
  Linux). Notes:
  - `onnxruntime-ep-openvino` 1.7.0 fails to create the EP on ORT 1.31 (the EpContextConfig family it requires arrives with the ORT 1.32 migration; re-evaluation is a follow-up)
    (`Experimental function OrtEpApi_ReleaseEpContextConfig_SinceV28 is not
    available in this build`); LinML falls back cleanly.
  - The older `onnxruntime-openvino` 1.24.1 package does **not** work with ORT
    1.31: its EP uses ORT's internal provider-bridge interface, which is not
    ABI-stable across versions, and it segfaults in the EP constructor.
  - Earlier reports of "0 devices" were not caused by a missing `plugins.xml`
    (neither wheel ships one; OpenVINO discovers its device plugins without
    it). An EP only appears in `GetEpDevices` once its library is registered
    (`--ep-library` / `LINML_EP_LIBRARIES`).
  - Only the CPU device is verified; GPU/NPU need Intel hardware to test.
- **MIGraphX plugin EP (AMD GPU):** AMD publishes no prebuilt plugin, so
  LinML builds `libmigraphx-ep.so` from
  [onnxruntime-ep-amdgpu](https://github.com/onnxruntime/onnxruntime-ep-amdgpu)
  with `scripts/build-migraphx-ep.sh`. The `MIGraphX EP plugin` workflow runs
  that script in `rocm/dev-ubuntu-24.04:10.0.0-full`, and a manual run with
  `publish` attaches the archive to an `ep-migraphx-<version>` release. Every
  input is pinned by commit or sha256: the EP release-branch commit, the ORT
  1.31.0 release tarball, the `migraphx_libs` 2.17.0 wheel and the MIGraphX
  headers. Notes:
  - Building needs no GPU. At run time the host needs ROCm with MIGraphX
    **>= 2.17** (`libmigraphx_c.so.3`). Older MIGraphX lacks symbols the EP uses
    and fails to load. The plugin's RUNPATH is `$ORIGIN:/opt/rocm/lib`.
  - The EP is built against the ORT 1.31.0 headers and negotiates the plugin
    API down to v24.
  - Not yet verified on AMD hardware in this repo.
- **TensorRT-RTX WSL2 fallback build (NVIDIA):** Under WSL2 the stock PyPI
  wheel registers but exposes **zero devices**: ORT reports the GPU with the
  virtual PCI vendor `0x1414` and bus id `176e:00:00.0`, which
  `cudaDeviceGetByPCIBusId` rejects (`rc=101`), while CUDA sees the real device
  as `0000:0B:00.0`. Root cause and measurements:
  `evidence/trt-rtx-wsl2-block.md`; upstream issue
  [#13](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/issues/13), fix proposed
  in [PR #12](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/pull/12). LinML
  publishes a patched build (release
  `ep-trt-rtx-wsl2-0.4.0-wsl2p2`). Since 0.4.2 the catalog selects it by default
  on WSL2 with GPU passthrough (`/dev/dxg`) and `EnsureReadyAsync(AllowDownloads: true)`
  installs it; set `LINML_TRT_RTX_WSL2=0` to opt out. From the CLI:
  ```
  linml setup --trt-rtx-wsl2                      # patched EP (or: bash scripts/fetch-ep-plugins.sh trt-rtx-wsl2)
  linml providers list                            # RTX GPU enumerated
  ```
  `linml setup` offers this automatically (never installs it unasked) when it
  detects WSL2 and an RTX Ampere+ GPU. On WSL2 the CLI prefers the patched build
  for `trt-rtx` (as does `env-gpu-deps.sh`); `TRT_RTX_CUSTOM_EP` overrides it (also in the catalog since 0.4.2). Notes:
  - The archive contains only the Apache-2.0 EP plugin `.so` (~5 MB, RUNPATH
    `$ORIGIN`); it dynamically links the TensorRT-RTX runtime by SONAME
    (`libtensorrt_rtx.so.1`, `libtensorrt_onnxparser_rtx.so.1`) and CUDA 13,
    which the stock `trt-rtx` wheel provides. It is built from EP 0.4.0 against the
    1.6.1 SDK; since the stock pin moved to 0.5.0 it runs on that wheel's TensorRT-RTX
    1.7.1 runtime (verified in WSL2 on an RTX 5070: `TensorrtRtxWsl2EndToEndTests`).
  - Built by `scripts/build-trt-rtx-ep.sh`, which pins the PR head commit and
    produces a byte-stable archive. It is **not** built in CI: the TensorRT-RTX
    SDK (headers + import libs) is under NVIDIA's license and cannot be
    downloaded automatically — unlike AMD's public ROCm image for MIGraphX.
  - **glibc floor.** The archive must load wherever the stock wheel does
    (`manylinux_2_35`: Ubuntu 22.04, glibc 2.35, libstdc++ 3.4.30). It is therefore
    built in an `ubuntu:22.04` container (`bash scripts/build-trt-rtx-ep-docker.sh`
    with `TRT_RTX_SDK` set), and `scripts/check-elf-floor.sh` fails the build if the
    library needs a newer `GLIBC_`, `GLIBCXX_` or `CXXABI_`. `0.4.0-wsl2p1` was built
    on a host with glibc 2.43 and needed `GLIBC_2.43`, so it did not load on Ubuntu
    24.04. Never build the release natively on a current distro.
  - **Upgrading.** The patched build records its version in `build-info.json`. An
    install of another version (such as `0.4.0-wsl2p1`) is replaced by the pinned one:
    `EnsureReadyAsync(AllowDownloads: true)`, `linml setup --trt-rtx-wsl2` and
    `scripts/fetch-ep-plugins.sh trt-rtx-wsl2` all check it, and `linml catalog install trt-rtx`
    upgrades a patched build that is already vendored (it never installs one where there is
    none). The build needs glibc 2.35 or newer, so on an older
    WSL2 distro (Ubuntu 20.04) `EnsureReadyAsync` returns `NotAvailable` instead of
    downloading it.
    With downloads disallowed, or if the download fails, the earlier build stays in use.
  - Verified in WSL2: the patched EP is *selected* (no fallback) and MNIST
    returns the exact output `[11, 22, 13, 24, 15, 26]`.
  - Superseded once PR #12 merges and NVIDIA ships a fixed wheel; the default
    `trt-rtx` pin is then enough.

## Up next

- ARM64 architecture
- Other Linux distributions (Debian, Fedora, etc.)
- CUDA 11.x, 12.x (unless using CUDA 12.x ORT variant)
- Self-contained deployment
- System-wide installation

## Test Matrix

| Suite | Tests | Status |
|-------|-------|--------|
| Policy | 25 | ✅ green |
| Runtime.Onnx | 43 | ✅ green |
| Catalog | 164 | ✅ green (incl. script/catalog pin agreement and `TensorRtDefaults`) |
| Integration | 20 | ✅ green (CPU/CUDA/TRT/TRT-RTX/OpenVINO/MIGraphX where hardware allows; honest skips elsewhere) |
| CLI | 232 | ✅ green (incl. Python-bindings, catalog, and serve tests; +4 `TRT_RTX_CUSTOM_EP` resolution tests) |
| **Total** | **484** | ✅ green (counts from the 2026-12-01 run of this branch; GPU and `CUDA_VISIBLE_DEVICES=''` variants not re-run for these counts) |

| Integration area | CPU | CUDA | Status |
|------------------|-----|------|--------|
| CPU inference | ✓ | N/A | ✅ 3/3, output `[11, 22, 13, 24, 15, 26]` (Gate C) |
| CUDA inference | N/A | ✓ | ✅ RTX 5070 (Gate D) |
| TensorRT | ✓ (GPU) | — | ✅ RTX 5070, exact logits, TRTKernel placement |
| TensorRT-RTX | — | ✅ (native Linux) | ✅ RTX 4090 Daytona; WSL2 honestly skipped |
| OpenVINO | ✓ | ✗ | ✅ plugin EP 1.6.1, Intel Xeon CPU; GPU/NPU untested |
| MIGraphX | ✅ (Daytona) | N/A | ✅ MI355X gfx950, exact logits |
| Fallback | ✓ | ✓ | ✅ soft/hard selection, execution-time fallback |
| serve (long-lived) | ✓ | ✓ | ✅ warmup, reuse, error envelopes, reopen-after-poison |
| Publish verification | ✓ | ✓ | ✅ `verify-linux-publish.sh` all PASS |

## Evidence Files

Evidence is generated during gate execution and stored in `evidence/` (gitignored):

- `provenance.json` — commit, host, SDK, ORT versions, driver, fixture checksum
- `cpu-run.json` — actual CPU inference output and diagnostics
- `cuda-run.json` — actual CUDA inference output and profiling evidence
- `fallback-run.json` — CUDA unavailable with explicit CPU fallback
- `required-provider-failure.json` — hard selection failure and exit code
- Test logs, publish verification logs
