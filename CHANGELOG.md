# Changelog

All notable changes to LinML are documented here. This project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `linml compile --verify` (opt-in): after compiling, loads the artifact into a session for the same provider and publishes it only if it loads. An artifact ONNX Runtime rejects is not written, and the result row reports the load error with `success: false`. The row also gains a `verified` field, true only when the check ran and passed. Off by default because it costs a session creation (for TensorRT-RTX, its engine build).

### Fixed
- The Python wrapper no longer sets `DOTNET_ROOT` (or prepends to `PATH`) just because `~/.dotnet` exists. The .NET SDK creates that directory for first-run files even when .NET is installed elsewhere, which made `linml` exit with status 131. The override now requires `~/.dotnet` to hold a `dotnet` executable and a .NET 10 runtime.
- `linml compile --allow-partial` no longer leaves a compiled artifact in the cache that ONNX Runtime cannot load. When nothing was compiled (no `EPContext` node in the output, main graph or control-flow subgraph) no artifact is written and the provider reports `unsupported`; for the built-in cpu, cuda and trt providers that is the result strict mode already gave. On the built-in TensorRT provider the old output held fused `TRTKernel` nodes that no runtime can resolve, so every later `linml run` logged "Compiled artifact ... rejected" and silently fell back to the original model while still passing. **Behaviour change:** `compile --allow-partial` on cpu, cuda and trt (and any provider that compiles zero nodes) now exits 1 with `success: false` instead of exiting 0 with `success: true` (a matrix run exits 1 only when no provider compiled); `unsupported` is unchanged, `artifactBytes` is 0, and the cpu and cuda passthrough files, which were plain re-serialized copies of the model, are no longer cached.
- Cached artifacts written by earlier versions for such a compile (no `EPContext` node) are ignored at session creation, and removed by the next cache-keyed `linml compile --allow-partial` (no `--output`) for the same model, provider and options that again compiles nothing. `linml cache clear --provider <name> --yes` removes them directly.

## [0.6.2] - 2026-11-29

### Added
- Qualcomm Hexagon NPU detection in linml setup: fastrpc device nodes and remoteproc ADSP/CDSP firmware probing recommend QNN on aarch64 Snapdragon/Dragonwing hosts.
- Placement-aware probes: the execution probe now verifies per-node provider placement and reports CPU-fallback operators, not just output correctness.
- PyPI trusted publishing in the release workflow; pip install linml becomes real with this tag.

### Changed
- ONNX Runtime 1.32 across all pins, execution-verified bitwise-correct on cpu/cuda/trt-rtx.
- Probe cache honors XDG_CACHE_HOME and tolerates read-only homes and working directories.

## [0.7.2] - 2026-12-01

### Fixed
- Align the Python package version with the release tag so PyPI accepts the 0.7.2 distributions.
- Upgrade the release workflow's setup-python action to v7 to use its supported Node.js runtime.

## [0.7.1] - 2026-12-01

### Fixed
- Windows Release tests now exercise Linux setup recommendations with an explicit host-platform fixture and report unsupported plugin platforms accurately.
- Probe and serve subprocess tests launch the CLI apphost or DLL correctly on Windows. Probe falls back to the framework-dependent DLL when no apphost is present.
- Windows shell integration tests use Git Bash when available, TensorRT-RTX fake registration tests avoid Linux-only ABI checks, and provider listing tests account for unsupported platforms.

## [0.7.0] - 2026-12-01

### Added
- **AOT compilation and preparation.** `linml prepare` optimizes and dynamically quantizes ONNX models. `linml compile` builds execution-provider-specific artifacts, supports partial compilation for heterogeneous graphs, and checks artifact compatibility before reuse. Probe results can verify compile support per provider.
- **`linml cache` command.** List, prune, and clear compiled models, probe-warmed artifacts, and ORT `ep.context` blobs, with provider and model metadata, dry-run previews, and confirmation for deletion.
- **Native bindings.** A NativeAOT C ABI library exposes the same session pipeline as the CLI. Python gains an in-process backend and a manylinux x86_64 wheel with the native library; new Go and Rust bindings provide the same session API.
- Zero-configuration device selection registers installed provider plugins automatically.

### Changed
- CLI and in-process sessions now share execution-provider library resolution and session setup.

### Fixed
- Resolve inherited provider library mappings before plugin registration, so explicit mappings are honored consistently.
- Refactor provider and artifact handling for clearer control flow.


## [0.6.1] - 2026-11-29

### Added
- **CUDA 12 TensorRT-RTX variant.** `linml catalog install trt-rtx` now selects the `cu12` or `cu13` wheel by the installed NVIDIA driver version (queried without initializing CUDA), with `LINML_TRT_RTX_CUDA_VARIANT` as an override. cu12 covers x64 only, matching NVIDIA's published matrix; aarch64 remains cu13.
- **`linml probe`: execution-verified provider probing.** Spawns `linml run` of an embedded tiny fixture model as a sacrificial child process per provider, so a native crash kills only the child, then compares output values against the fixture's expected outputs. Verdicts cache in `~/.cache/linml/probe-cache.json` keyed by provider, platform, ORT version, vendored EP build, and NVIDIA driver version, so repeat probes are cheap and driver or EP upgrades invalidate stale verdicts.
- **EP device pairings in discovery and `linml providers list`.** `ProviderDiscoveryReport.EpDevices` records which execution provider exposes which hardware device (type, vendor, PCI vendor/device ids) from ORT's `GetEpDevices`. `providers list` prints per-provider device counts and the pairing detail, distinguishing "registered but zero devices here" from a failed EP.
- **`EpContextCache`: compiled-model cache slice.** Deterministic context-file paths keyed by EP, ORT version, and SHA-256 of the model bytes, plus `ep.context_enable`/`ep.context_file_path` session wiring. Compiled blobs survive process restarts; runtime upgrades invalidate naturally.

### Fixed
- **linux-arm64 publishes ship a working ONNX Runtime.** `Microsoft.ML.OnnxRuntime.Gpu` has no linux-arm64 native assets, so self-contained arm64 publishes silently omitted `libonnxruntime.so` and every EP failed at the type initializer. The CPU package now supplies the arm64 native binaries for that RID only (compile assets excluded; the managed assembly identity is unchanged). Found and verified on real Qualcomm hardware.
- **QNN initializes the Hexagon NPU out of the box.** ORT's QNN backend manager leaves `ADSP_LIBRARY_PATH` empty and HTP device creation fails with `QNN_DEVICE_ERROR_INVALID_CONFIG`. LinML now sets it to the vendored plugin directory at registration time when unset or empty (a user-set value wins). Verified on a Qualcomm Dragonwing device: execution on the Hexagon DSP with correct output.
- **ARM64 CI sources the ONNX Runtime native library from NuGet.** Microsoft publishes no `onnxruntime-linux-aarch64` release tarball for 1.31.0; the job now extracts the arm64 native assets from the CPU nuget package.


## [0.6.0] — 2026-10-22

### Changed
- **TensorRT-RTX 1.7.** The stock `trt-rtx` pin is `onnxruntime-ep-nv-tensorrt-rtx-cu13` **0.5.0** (x86_64 `manylinux_2_28` and aarch64 `manylinux_2_35`, as before), which bundles TensorRT-RTX **1.7.1** instead of 1.6.1. Same ABI and minimum ORT (1.24). TensorRT-RTX engines are not forward-compatible, so an engine cache built under 1.6.1 (`trt_engine_cache_enable`) is rebuilt.
- **A vendored 0.4.0 wheel is replaced.** The wheel records no version, so the installer and `scripts/fetch-ep-plugins.sh` now treat the versioned runtime it bundles (`libtensorrt_rtx.so.1.7.1`) as the marker of the pinned build: a 0.4.0 install in the same directory is replaced, verified before the old directory is touched. `PluginPackageSpec.VersionMarkerFile` is the internal opt-in.
- The SONAME links (`libtensorrt_rtx.so.1`, `libtensorrt_onnxparser_rtx.so.1`) now follow whichever runtime version the directory holds instead of a hardcoded 1.6.1, which would have left the 0.5.0 EP unable to load.
- The patched WSL2 build stays at `0.4.0-wsl2p2` and is not rebuilt: the fix is expected upstream ([NVIDIA/TensorRT-RTX-EP-ABI#12](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/pull/12)). It links the stock wheel's runtime by SONAME and is verified on TensorRT-RTX 1.7.1 in WSL2.

### Fixed
- **A plugin library in `LINML_EP_LIBRARIES` that fails to load no longer breaks every command.** On a host with the MIGraphX plugin vendored but no ROCm (`libmigraphx_c.so.3` missing), sourcing `scripts/env-gpu-deps.sh` mapped MIGraphX anyway, and `providers list`, `doctor`, `run`, `serve` and `bench` all exited with an unhandled `ArgumentException` (`Failed to register EP plugin library`). Such a library is now skipped with a warning on stderr and not passed on, so other providers work; `doctor` reports it under its own provider. A library given with `--ep-library`, or the one for the provider requested with `--provider`, still fails as before.
- **`env-gpu-deps.sh` maps MIGraphX only when ROCm is present.** The vendored plugin is added to `LINML_EP_LIBRARIES` only when `libmigraphx_c.so.3` resolves (`LD_LIBRARY_PATH` or the `ldconfig` cache), and a vendored mapping left by an earlier source is removed when it does not. A MIGraphX mapping you set to another path is kept.
- **`run --require-provider` matches `doctor` on hosts that cannot run a provider.** A required provider this host lacks the hardware or architecture for (MIGraphX without ROCm, QNN off aarch64) is reported as not applicable, with no `linml catalog install` hint, whether or not its plugin is vendored. The install hint remains for a plugin that could run here but is not installed. Provider selection failures use the same rule.
- **`env-gpu-deps.sh` no longer drops mappings when sourced from zsh.** The cleanup of stale TensorRT-RTX and OpenVINO mappings split `LINML_EP_LIBRARIES` by `IFS`, which zsh does not do, so it could discard unrelated mappings. It now behaves the same in bash and zsh.

### Added
- **QNN in the catalog.** `linml catalog install qnn` installs the Qualcomm QNN plugin (`onnxruntime-qnn` 2.6.0, aarch64) on Snapdragon aarch64 hosts. On other architectures the catalog reports it as not applicable, `catalog install` refuses without downloading it, and `setup --all` and `doctor` skip it with the reason. Not verified on hardware.

## [0.5.1] — 2026-10-12

### Fixed
- **The patched WSL2 TensorRT-RTX build now loads on Ubuntu 24.04 and 22.04.** The `0.4.0-wsl2p1` archive was built on a host with glibc 2.43 and needed `GLIBC_2.43` (also `GLIBCXX_3.4.32`, `CXXABI_1.3.15`), so registration failed with ``libm.so.6: version `GLIBC_2.43' not found`` on every WSL2 distro or container older than the build host, including Docker Desktop containers on Ubuntu 24.04 (glibc 2.39). The pin is now `0.4.0-wsl2p2` (release `ep-trt-rtx-wsl2-0.4.0-wsl2p2`), built in an `ubuntu:22.04` container (glibc 2.35, libstdc++ 3.4.30: the floor of the stock wheel). The zip layout and install path are unchanged. The patched build now declares a glibc 2.35 minimum (the stock wheel is `manylinux_2_28`), so on a WSL2 distro older than that `EnsureReadyAsync` returns `NotAvailable` before downloading it.
- **A vendored `0.4.0-wsl2p1` is replaced.** `p1` and `p2` share one install directory, and the installer treated any library already there as installed, so a host that had `p1` would have kept the broken library. The patched build's `build-info.json` records its `epVersion`; an install of another version is now replaced by the pinned one, with the download verified before the old directory is touched. This applies to `EnsureReadyAsync(AllowDownloads: true)`, `linml setup --trt-rtx-wsl2` and `scripts/fetch-ep-plugins.sh trt-rtx-wsl2`. `linml catalog install trt-rtx` (or `all`) upgrades a patched build that is already vendored when it installs the wheel on a WSL2 host, and, as before, never installs one where there is none. The replacement is verified before the old directory is touched, and a failed move puts the old build back. With downloads disallowed, or if the download fails, the earlier build stays in use, and if it fails to load the error names the vendored and pinned versions.

### Added
- **Build gate.** `scripts/check-elf-floor.sh` fails if a plugin library needs a newer `GLIBC_` than 2.35, `GLIBCXX_` than 3.4.30 or `CXXABI_` than 1.3.13, and prints the offending symbols. `scripts/build-trt-rtx-ep.sh` runs it on its output, so a build on a new host cannot be packaged. `scripts/build-trt-rtx-ep-docker.sh` runs the build in `ubuntu:22.04` (`scripts/docker/trt-rtx-ep-build.Dockerfile`), with the TensorRT-RTX SDK and CUDA toolkit mounted from the host.
- **Published-pin check.** With `LINML_CATALOG_NETWORK_TESTS=1`, a test downloads the pinned archive, verifies its sha256 and `epVersion`, and applies the same gate.
- `PluginPackageSpec.VersionManifestFile`, an internal opt-in for packages that record their build version. `IExecutionProvider`, `EnsureOptions` and `ProviderEnsureResult` are unchanged.

## [0.5.0] — 2026-10-12

### Added
- **TensorRT-RTX on Linux aarch64 (SBSA).** NVIDIA's TensorRT-RTX 1.6 supports Ubuntu 24.04 SBSA. `PluginPackageSpec.TensorrtRtx` is now the wheel for the host's architecture: `x86_64` as before, and `manylinux_2_35_aarch64` (EP 0.4.0, same bundled TensorRT-RTX 1.6.1 runtime) on aarch64 hosts. The plugin gate follows the spec's architecture, and the WSL2 variant stays x86_64 only. `scripts/fetch-ep-plugins.sh` has a `fetch_trt_rtx_arm64` function, chosen for aarch64 hosts. The aarch64 wheel installs to `ep-plugins/trt-rtx-arm64/`, beside the x86_64 one, so an x86_64 install is never mistaken for it. Both the catalog and the fetch script refuse a glibc older than 2.35 before downloading it. Not yet verified on aarch64 hardware.

### Fixed
- **Provider labels.** With no `--provider`, `run`, `serve` and `--profile` reported `requested: cpu` while running the best available provider. They now report `requested: auto`, and `requestedProvider` is `null` in JSON. Auto selection never counts as a fallback.
- **Explicit requests fall back to CPU.** A failed `--provider X` now falls back to CPU, not to another accelerator such as TensorRT.
- **`providers list` matches `doctor`.** Catalog plugins are registered before discovery, so trt-rtx and OpenVINO appear. A plugin registered with no EP devices is marked as such. `providers list` also gained `--root`.
- **`catalog list` status.** Plugin status is read after the resolvable plugins are registered, so a working trt-rtx reads `Ready`. `catalog install` also prints the active library when it differs from the installed one.
- **`doctor --model`.** The smoke Load phase counts plugin EP devices, as the plain readiness probe does, and each provider gets its catalog libraries. trt-rtx no longer reads NOT READY in smoke mode.
- **Readiness messages.** A plugin that is loaded but has no devices now says so. It no longer suggests a missing library.
- **`serve --port` on `localhost`.** Requests to `http://localhost:<port>` reached a .NET default 404 page. The loopback host is now also registered as a prefix.
- **Usage errors.** Missing or unknown options print one message and exit `2`, as documented, instead of dumping the full help.
- **`--json` help.** It is listed once per command. The global option works before or after the subcommand.
- **Version.** `--version` reports the latest release line (`VersionPrefix` was stuck at 0.2.0).

## [0.4.2] — 2026-10-12

### Changed
- **`EnsureReadyAsync` now installs and registers the patched TensorRT-RTX build on WSL2.** On WSL2 with GPU passthrough (`/dev/dxg` present), `ExecutionProviderCatalog` vendors the stock wheel (for its runtime libraries) and then the patched build when `AllowDownloads` is true, and registers only the patched build. The stock plugin is never registered on that path, so ORT's one-registration-per-EP-name rule no longer leaves a zero-device registration behind. A clean WSL2 host reaches `Downloaded` with the GPU exposed, with no `linml setup --trt-rtx-wsl2`, `LD_LIBRARY_PATH`, `LINML_EP_LIBRARIES` or restart. With downloads disallowed and a build missing it returns `DownloadDisallowed`; a zero-device result reports a WSL2-specific `NoDevices` and does not fall back to stock.
- **Default on, opt-out.** Set `LINML_TRT_RTX_WSL2=0` to keep the stock wheel on WSL2. Existing script/CLI installs are reused unchanged. WSL1 (no `/dev/dxg`) and non-WSL hosts behave as before.

### Added
- `TRT_RTX_CUSTOM_EP` is honoured by the catalog (previously CLI only) and outranks the WSL2 build.

## [0.4.1] — 2026-10-12

### Added
- **`linml setup` vendors GPU runtime libraries** — cuDNN 9 and TensorRT 10 (pinned pip wheels, same pins as `scripts/setup-gpu-deps.sh`) are installed into `~/.local/linml-deps` when an NVIDIA GPU is detected, including under WSL2.
- **Vendored GPU libraries load without `LD_LIBRARY_PATH`** — the CLI, `ExecutionProviderCatalog`, session creation and the readiness probes preload them (SONAME-matched; public `GpuDependencyLoader.PreloadVendored()` for apps that open ORT sessions themselves), so `TensorrtExecutionProvider` no longer fails with `libnvinfer.so.10: cannot open shared object file` unless the env script was sourced. A library the loader already resolves by name is left alone.
- **`linml setup --trt-rtx-wsl2`** — opt in to the patched TensorRT-RTX EP for WSL2 from the CLI (SHA-256 verified; installs the stock wheel's runtime libraries first). Detected WSL2 + RTX hosts see it under "Opt-in available"; it is never installed without the flag. On WSL2 the patched build is now preferred over the stock wheel by library resolution and `doctor`, without needing `env-gpu-deps.sh`.
- **`linml doctor`** reports a "GPU runtime libraries" section on NVIDIA hosts.
- **`linml doctor` hint** when vendored GPU libraries or plugin EPs exist on disk but a provider still fails with a native library-load error: it suggests upgrading `linml` or sourcing `env-gpu-deps.sh`, and exposes a `hints` array in `--json` output.
- `--root` is honoured for GPU libraries: `ExecutionProviderCatalog.Create(root)` and any CLI command given `--root` preload from that root ahead of `LINML_DEPS` and the default root.
- cuDNN setup also preloads the cuBLAS 13 / NVRTC libraries its wheel vendors under `nvidia/cu13/lib` (`env-gpu-deps.sh` now adds that directory too).
- `setup` detects Intel GPUs and NPUs from sysfs, so OpenVINO is recommended next to a non-Intel CPU when an Intel accelerator is present.

### Changed
- **`linml setup` recommends OpenVINO only for Intel hardware.** The plugin EP registers but exposes no devices on AMD CPUs; the skip is printed, and `--all` still installs it.
- Plugin extraction also keeps top-level `*.md` notices (e.g. `PATCH-NOTICE.md`) and the one-level `licenses/` directory, so redistributed plugins keep their licence and third-party notices. Re-run `linml setup --force` (or `--trt-rtx-wsl2 --force`) to add them to an existing install.

### Fixed
- `setup` no longer fails when pip is missing: the GPU library step is reported as `Skipped` and the exit code is unchanged. GPU libraries are only ever recommended on linux-x64 with an NVIDIA GPU, even with `--all`, and the script-only `tensorrt-lean` is no longer installed by `setup`.
- WSL2 eligibility for the patched TRT-RTX plugin, and the stock `trt-rtx` recommendation, consider every NVIDIA device rather than the first.
- On WSL2 an inherited `LINML_EP_LIBRARIES` mapping that points at the stock wheel no longer hides an installed patched build; an explicit `--ep-library`, `TRT_RTX_CUSTOM_EP` or any other custom path still wins. Registering the patched build without the stock runtime reports a clear error instead of a native load failure.
- The CUDA sticky-error clearing retries its CUDA runtime lookup instead of caching an early failure (for example a CPU session created first).
- Re-sourcing `env-gpu-deps.sh` replaces a stale `openvino=` mapping while keeping other mappings and any canonical OpenVINO override.
- **`bench --all-ready` failed the CUDA entry on WSL2** with `CUDA failure 101: invalid device ordinal` whenever TensorRT ran first. The TensorRT EP leaves a handled error latched in the thread's CUDA state (WSL2 virtual PCI bus id lookup) and the CUDA EP then reported it as its own; the stale error is now cleared after each session is created.
- `scripts/env-gpu-deps.sh` registered OpenVINO under the alias `openvino`, which LinML discovery does not attribute to the plugin; it now uses the catalog name `linml.openvino`.

## [0.4.0] — 2026-10-12

### Added
- **Python package** — `linml` with `InferenceClient` and `InferenceSession`, plus a CLI wheel that bundles the `linml` binary. Results expose per-run `LatencyMs` and node placement diagnostics.
- **Patched TensorRT-RTX plugin EP for WSL2 (opt-in)** — fixes the stock plugin registering but exposing zero devices under WSL2 (virtual PCI vendor `0x1414` rejected by `cudaDeviceGetByPCIBusId`). Install with `bash scripts/fetch-ep-plugins.sh trt-rtx-wsl2`; the default `trt-rtx` pin is unchanged. Library resolution is `TRT_RTX_CUSTOM_EP` → vendored WSL2 build → stock wheel, and the CLI now honours `TRT_RTX_CUSTOM_EP`.
- **`scripts/build-trt-rtx-ep.sh`** — reproducible build of the patched plugin.

### Fixed
- **Python**: scalar (rank-0) tensors handled correctly; unsupported boolean tensors raise a clear `ValueError`; `linml.doctor()` validates inputs; the CLI wrapper can no longer recurse when locating the binary.
- **Python**: session manager verifies the server is serving the requested model before reusing it, supports IPv6 hosts, and uses separate startup and request timeouts.
- **ARM64**: `linml setup` dry-run correctly detects already-installed plugins.
- **Release**: self-contained `linux-arm64` publish now restores its runtime identifier explicitly, and publish verification no longer executes the arm64 binary on the x64 runner (arm64 is verified natively in CI).
- **CI (ARM64)**: ONNX Runtime native libs and `LD_LIBRARY_PATH` configured; integration tests excluded from the ARM64 job.

## [0.3.0] — 2026-10-12

### Added
- **`linml inspect`** — inspect ONNX models without inference. Reports model identity (SHA-256, size), IR version, opset imports, producer metadata, input/output tensor shapes & dynamic dimensions, graph structure, and per-EP compatibility warnings.
- **`IModelInspector` / `ModelInspectionReport`** — strongly-typed contracts in `LinML.Contracts` for programmatic inspection.
- **`OnnxModelInspector`** — combines streaming protobuf parsing with `InferenceSession` metadata.
- **`EpCompatibilityAnalyzer`** — static analysis of operators, opsets, and tensor dimensions for EP-specific warnings (CUDA, TensorRT, OpenVINO, MIGraphX).
- **`OnnxProtobufReader`** — zero-dependency streaming Protocol Buffers reader for ONNX ModelProto; safely skips large tensor initializers.
- **ARM64 (aarch64) support** — self-contained `linux-arm64` CLI binary published to releases; CI builds and tests on `ubuntu-24.04-arm` runners.
- **Expanded distro support** — verified on Fedora 40+, RHEL 9 / Rocky / Alma 9, openSUSE Tumbleweed / Leap 15.6+, Arch Linux (all glibc-based x86_64).

### Fixed
- **Memory**: `InspectAsync` streams via `FileStream` instead of `ReadAllBytesAsync` — no OOM on large models.
- **Safety**: `ReadVarint` capped at 10 bytes; all length-delimited seeks validated against stream bounds; malformed input throws `InvalidDataException`.
- **Robustness**: Protobuf parser no longer crashes/loops on corrupted ONNX files.
- **Fallback**: When `InferenceSession` fails to open, inspector attempts protobuf tensor extraction (hook in place; full fallback planned).
- **Output**: Human-readable report now shows symbolic dimensions for **outputs** (previously only inputs).
- **Fixtures**: Test fixture regenerated with `x`/`y` tensor names; `inputs.json`, `fixture-manifest.json`, and all 6 integration test files updated consistently.
- **CI**: GitHub Actions upgraded to latest versions (checkout v7, setup-dotnet v6, upload-artifact v7, download-artifact v8) — no Node.js 20 deprecation warnings.
- **Installer**: `scripts/install.sh` auto-detects x86_64 vs aarch64 and downloads appropriate binary.

## [0.2.0] — 2026-10-12

### Added
- **`linml setup`** — hardware-aware environment bootstrap. Probes host compute accelerators (NVIDIA GPUs, Intel CPUs/GPUs, AMD ROCm GPUs, CPU vector extensions) and automatically installs matching vendor plugin EPs.
- **`linml catalog`** — plugin EP catalog CLI: `list`, `install`, `install all` with SHA-256 verification.
- **`LinML.Catalog` library** — Linux counterpart to Windows ML's `ExecutionProviderCatalog`:
  - Built-in EPs: `CPUExecutionProvider`, `CUDAExecutionProvider`, `TensorrtExecutionProvider`
  - Plugin EPs: `OpenVINOExecutionProvider` (1.6.1), `NvTensorRTRTXExecutionProvider` (0.4.0), `MIGraphXExecutionProvider` (2611.1)
  - Automatic vendoring, SHA-256 verification, dynamic registration, session attachment via `AppendFromCatalog()`
  - Shared `PluginLibraryRegistry` with CLI
- **MIGraphX EP plugin** (CI-built):
  - Source: `onnxruntime-ep-amdgpu`, pinned to 2611.1
  - Built in ROCm 10.0 container (`rocm/dev-ubuntu-24.04:10.0.0-full`)
  - SHA-256 verified artifacts uploaded to GitHub Release `ep-migraphx-<version>`
  - Catalog pins by URL + SHA-256; published release never overwritten

### Fixed
- **Verification**: All plugin EPs verified with SHA-256; catalog refuses mismatched downloads.
- **WSL2**: TensorRT-RTX EP correctly detected as WSL2-incompatible (virtual PCI constraint).
- **Dependencies**: `scripts/setup-gpu-deps.sh` installs cuDNN 9.x + TensorRT 10.x to `~/.local/linml-deps`.
- **Environment**: `scripts/env-gpu-deps.sh` exports `LD_LIBRARY_PATH` and `LINML_EP_LIBRARIES`.

## [0.1.0] — 2026-10-11

### Added
- Initial release: `LinML.Contracts`, `LinML.Policy`, `LinML.Runtime.Onnx`, `LinML.Catalog`, `LinML.Cli`
- Core commands: `linml run`, `linml doctor`, `linml providers list`, `linml bench`, `linml serve`
- Built-in EPs: CPU, CUDA, TensorRT
- Fallback policy (soft CUDA → CPU, hard CUDA → failure)
- Benchmarking suite with throughput, percentiles, cold-start
- Persistent session serving (`linml serve` HTTP REST + JSON Lines stdio)
- WSL2 development workflow scripts

---

For full release notes, see [GitHub Releases](https://github.com/mesalimllc/LinML/releases).
