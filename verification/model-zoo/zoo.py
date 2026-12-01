#!/usr/bin/env python3
"""LinML model-zoo verification harness (MesilimLLC/LinML#73).

Drives the shipped CLI surface (`linml inspect`, `run`, `compile`, `cache`) over a
pinned corpus of real ONNX models and records one verdict file per matrix cell,
then evaluates the pre-registered gates in thresholds.json.

Subcommands:
  admit   fetch each model at its pinned revision, verify SHA-256 and size, run the
          automatic admission checks, and record what `linml inspect` observed
  run     execute the matrix (model x provider x leg) in child processes
  gate    evaluate a results directory against thresholds.json (+ optional triage)
  freeze  write freeze.json pinning the corpus, thresholds and harness hashes

Python 3.10+, standard library only. Every native call runs in a child process with a
per-model timeout, so a crashing or hanging EP produces a verdict record instead of
taking the run down.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import random
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CORPUS_PATH = HERE / "corpus.json"
THRESHOLDS_PATH = HERE / "thresholds.json"
FREEZE_PATH = HERE / "freeze.json"

CELL_SCHEMA = "linml-zoo-cell/v1"

EP_NAMES = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "trt": "TensorrtExecutionProvider",
    "trt-rtx": "NvTensorRTRTXExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "qnn": "QNNExecutionProvider",
    "migraphx": "MIGraphXExecutionProvider",
}
EP_SHORT = {v: k for k, v in EP_NAMES.items()}
CPU_EP = EP_NAMES["cpu"]

# The `linml run --inputs` schema accepts only these element types (docs/input-schema.md).
SUPPORTED_DTYPES = {"float32", "float16", "int64", "int32"}

# Host-inapplicability markers: the not-applicable markers `linml probe` uses, plus the
# selection-time failures that happen before any model-specific session exists ("Provider
# selection failed", a registered EP that exposes no devices). Exit code 3 alone is not a
# skip: LinML also returns it when an installed provider fails to build a session for this
# particular model, which is a real compatibility failure that must be triaged.
# Host-inapplicability is stated only in LinML's own error line, e.g. "... is not applicable on
# this host", "... exposes no EP devices on this host", "Failed to register EP plugin library".
# Forwarded exception text is never scanned: a model-specific failure can quote words such as
# "not available", and that must stay a failure to triage.
HOST_SKIP_MARKERS = ("on this host", "not vendored", "failed to register ep plugin library")

# Short bound for `linml cache list`: a metadata scan, never worth a model-sized timeout.
CACHE_PROBE_TIMEOUT = 60.0

# Emitted by LinML's run path (EpGraphAssignment.cs, ProviderClaimedNoNodesException) when a
# provider accepts the session but claims none of the model's nodes. That is a property of
# (provider, model), not of the host, so it is `unsupported`, never a host skip.
CLAIMED_NO_NODES_MARKER = "claimed none of the model's nodes"

PROVIDER_LEGS = ("run-cold", "compile-strict", "compile-partial", "run-warm")
AUTO_LEG = "run-auto"

FAILING_STATUSES = {"fail", "timeout", "crash", "flaky", "harness-error"}


class AdmissionError(Exception):
    pass


# ---------------------------------------------------------------- small helpers


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def tail(text: str, lines: int = 20) -> str:
    return "\n".join(text.splitlines()[-lines:])


def cell_id(model: str, provider: str, leg: str) -> str:
    return f"{model}/{provider}/{leg}"


def cell_file(out: Path, cid: str) -> Path:
    return out / "cells" / (cid.replace("/", "__") + ".json")


# ---------------------------------------------------------------- freeze state


def freeze_hashes() -> dict[str, str]:
    return {
        "corpus.json": sha256_file(CORPUS_PATH),
        "thresholds.json": sha256_file(THRESHOLDS_PATH),
        "zoo.py": sha256_file(Path(__file__).resolve()),
    }


def freeze_state() -> dict[str, Any]:
    """Frozen only when freeze.json exists and every pinned hash still matches."""
    current = freeze_hashes()
    if not FREEZE_PATH.exists():
        return {"frozen": False, "reason": "freeze.json absent", "hashes": current}
    pinned = load_json(FREEZE_PATH).get("hashes", {})
    mismatched = sorted(k for k in current if pinned.get(k) != current[k])
    if mismatched:
        return {"frozen": False, "reason": f"changed since freeze: {', '.join(mismatched)}", "hashes": current}
    return {"frozen": True, "reason": None, "hashes": current}


# ---------------------------------------------------------------- corpus + store


def load_corpus() -> dict[str, Any]:
    corpus = load_json(CORPUS_PATH)
    ids = [m["id"] for m in corpus["models"]]
    if len(ids) != len(set(ids)):
        raise SystemExit("corpus.json: duplicate model ids")
    return corpus


def select_models(corpus: dict[str, Any], only: list[str] | None) -> list[dict[str, Any]]:
    models = corpus["models"]
    if not only:
        return models
    known = {m["id"] for m in models}
    unknown = sorted(set(only) - known)
    if unknown:
        raise SystemExit(f"unknown model id(s): {', '.join(unknown)}")
    return [m for m in models if m["id"] in only]


def default_store() -> Path:
    env = os.environ.get("LINML_ZOO_STORE")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "linml-zoo" / "models"


def model_file(store: Path, model: dict[str, Any]) -> Path:
    return store / model["id"] / Path(model["source"]["path"]).name


def fetch(model: dict[str, Any], store: Path, *, opener=urllib.request.urlopen) -> dict[str, Any]:
    """Download (if needed) and verify size + SHA-256. Never trusts a file it did not verify."""
    target = model_file(store, model)
    if target.exists() and target.stat().st_size == model["sizeBytes"] and sha256_file(target) == model["sha256"]:
        return {"path": str(target), "downloaded": False}

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    h = hashlib.sha256()
    size = 0
    with opener(model["source"]["url"]) as resp, open(part, "wb") as f:
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            h.update(chunk)
            size += len(chunk)
            f.write(chunk)
    digest = h.hexdigest()
    if size != model["sizeBytes"] or digest != model["sha256"]:
        part.unlink(missing_ok=True)
        raise AdmissionError(
            f"{model['id']}: fetched {size} bytes sha256={digest}, "
            f"expected {model['sizeBytes']} bytes sha256={model['sha256']}")
    os.replace(part, target)
    return {"path": str(target), "downloaded": True}


# ---------------------------------------------------------------- child processes


def run_cli(linml: str, args: list[str], *, env: dict[str, str] | None = None,
            timeout: float, cwd: Path | None = None) -> dict[str, Any]:
    """Run one CLI invocation in its own process group so a hang can be killed whole."""
    command = [linml, *args]
    started = time.monotonic()
    popen_kwargs: dict[str, Any] = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace",
                                env=env, cwd=str(cwd) if cwd else None, **popen_kwargs)
    except OSError as ex:
        return {"command": command, "exitCode": None, "timedOut": False, "crashed": False,
                "launchError": str(ex), "durationMs": 0, "stdout": "", "stderr": ""}
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        stdout, stderr = proc.communicate()
    return {
        "command": command,
        "exitCode": proc.returncode,
        "timedOut": timed_out,
        # A negative return code means the child died on a signal (SIGSEGV, SIGABRT...).
        "crashed": (not timed_out) and proc.returncode is not None and proc.returncode < 0,
        "launchError": None,
        "durationMs": int((time.monotonic() - started) * 1000),
        "stdout": stdout or "",
        "stderr": stderr or "",
    }


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def parse_json_stdout(stdout: str) -> Any:
    """`--json` output, tolerating stray lines before the document."""
    text = stdout.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener in ("{", "["):
        idx = text.find(opener)
        if idx >= 0:
            try:
                return json.JSONDecoder().raw_decode(text[idx:])[0]
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON document in stdout")


def error_reason(res: dict[str, Any]) -> str:
    if res.get("launchError"):
        return f"launch failed: {res['launchError']}"
    lines = [text.strip() for text in res["stderr"].splitlines() if text.strip()]
    for line in lines:
        if "Error" in line:
            return line
    return lines[-1] if lines else f"exit {res['exitCode']}, no stderr"


def _has_host_marker(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in HOST_SKIP_MARKERS)


def host_skip(text: str) -> bool:
    """True only when LinML's error line (the first line starting 'Error:') says the provider
    cannot run on this host. With no such line, the answer is no."""
    for line in text.splitlines():
        if line.startswith("Error:"):
            return _has_host_marker(line)
    return False


# ---------------------------------------------------------------- inputs


def inspect_model(linml: str, path: Path, timeout: float) -> dict[str, Any]:
    res = run_cli(linml, ["inspect", "--model", str(path), "--json"], timeout=timeout)
    if res["exitCode"] != 0:
        raise AdmissionError(f"inspect failed: {error_reason(res)}")
    return parse_json_stdout(res["stdout"])


def _resolve_dim(name: str, i: int, d: int, sym: str, dims: dict[str, Any], default_dim: Any) -> tuple[int, str]:
    if d > 0:
        return d, "static"
    if sym and sym in dims:
        return int(dims[sym]), f"dims[{sym}]"
    if default_dim is not None:
        return int(default_dim), f"defaultDim ({sym or 'unnamed'})"
    raise AdmissionError(f"input '{name}' dim {i} ({sym or 'unnamed'}) is dynamic with no binding")


def _resolve_tensor(tensor: dict[str, Any], dims: dict[str, Any], default_dim: Any) -> dict[str, Any]:
    name, dtype = tensor["name"], tensor["dataType"]
    if dtype not in SUPPORTED_DTYPES:
        raise AdmissionError(f"input '{name}' has element type {dtype}, which 'linml run' cannot feed")
    symbolic = list(tensor.get("symbolicDimensions", []))
    pairs = [_resolve_dim(name, i, d, symbolic[i] if i < len(symbolic) else "", dims, default_dim)
             for i, d in enumerate(tensor.get("shape", []))]
    return {"name": name, "type": dtype, "shape": [p[0] for p in pairs], "resolvedBy": [p[1] for p in pairs]}


def resolve_inputs(model: dict[str, Any], report: dict[str, Any], defaults: dict[str, Any]) -> list[dict[str, Any]]:
    """Concrete verification-time shapes for every model input, or AdmissionError."""
    spec = model.get("inputs", {})
    dims = spec.get("dims", {})
    default_dim = spec.get("defaultDim", defaults.get("defaultDim"))
    resolved = [_resolve_tensor(t, dims, default_dim) for t in report.get("inputs", [])]
    if not resolved:
        raise AdmissionError("inspect reported no inputs")
    unknown_values = set(spec.get("values", {})) - {r["name"] for r in resolved}
    if unknown_values:
        raise AdmissionError(f"value specs name inputs the model does not have: {sorted(unknown_values)}")
    return resolved


def _seed_for(base_seed: int, model_id: str, input_name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}|{model_id}|{input_name}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _default_rule(dtype: str) -> dict[str, Any]:
    """Floats default to U[0,1); ints default to {0,1}."""
    if dtype in ("float32", "float16"):
        return {"kind": "uniform", "low": 0.0, "high": 1.0}
    return {"kind": "int-range", "low": 0, "high": 2}


def _fill(rule: dict[str, Any], rng: random.Random, count: int, name: str) -> list[Any]:
    kind = rule["kind"]
    if kind == "constant":
        return [rule["value"]] * count
    if kind == "int-range":
        lo, hi = int(rule["low"]), int(rule["high"])
        return [rng.randrange(lo, hi) for _ in range(count)]
    if kind == "uniform":
        lo, hi = float(rule["low"]), float(rule["high"])
        return [round(lo + (hi - lo) * rng.random(), 6) for _ in range(count)]
    raise AdmissionError(f"input '{name}': unknown value kind {kind!r}")


def generate_inputs(model: dict[str, Any], resolved: list[dict[str, Any]], base_seed: int) -> dict[str, Any]:
    """Deterministic, seeded inputs, one RNG per (seed, model, input)."""
    values = model.get("inputs", {}).get("values", {})
    tensors = []
    for r in resolved:
        count = 1
        for d in r["shape"]:
            count *= d
        rule = values.get(r["name"]) or _default_rule(r["type"])
        rng = random.Random(_seed_for(base_seed, model["id"], r["name"]))
        tensors.append({"name": r["name"], "type": r["type"], "shape": r["shape"],
                        "data": _fill(rule, rng, count, r["name"])})
    return {"$schema": "https://linml.dev/schemas/input-v1.json", "tensors": tensors}


# ---------------------------------------------------------------- verdict parsing


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and v == v and v not in (float("inf"), float("-inf"))


def _summarize_outputs(doc: dict[str, Any]) -> list[dict[str, Any]]:
    outputs = []
    for o in doc.get("outputs") or []:
        data = o.get("data") or []
        outputs.append({"name": o.get("name"), "dataType": o.get("dataType"), "shape": o.get("shape"),
                        "elements": len(data), "nonFinite": sum(1 for v in data if not _is_finite_number(v))})
    return outputs


def run_verdict(doc: dict[str, Any], stderr: str) -> dict[str, Any]:
    """Verdict fields for a successful `linml run --json`."""
    placements: dict[str, int] = {}
    for p in doc.get("nodePlacements") or []:
        placements[p["provider"]] = placements.get(p["provider"], 0) + 1
    stderr_low = stderr.lower()
    # Artifact use is only observable when the session factory rejects one: the
    # success path logs at Information, below the CLI's Warning threshold.
    rejected = "compiled artifact" in stderr_low and "rejected" in stderr_low
    return {
        "requestedProvider": doc.get("requestedProvider"),
        "selectedProvider": doc.get("selectedProvider"),
        "fallbackOccurred": doc.get("fallbackOccurred"),
        "fallbackChain": doc.get("fallbackChain") or [],
        "placements": placements,
        "placementObservable": bool(placements),
        "outputs": _summarize_outputs(doc),
        "runtimeVersion": doc.get("runtimeVersion"),
        "modelSha256": (doc.get("model") or {}).get("sha256"),
        "artifactUse": "rejected" if rejected else "not-observable",
    }


def interpret_run(res: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if res["timedOut"]:
        return "timeout", {"reason": "child timed out (possible native hang)"}
    if res["crashed"]:
        return "crash", {"reason": f"child died on signal {-res['exitCode']}"}
    if res["exitCode"] == 0:
        try:
            doc = parse_json_stdout(res["stdout"])
        except ValueError:
            return "fail", {"reason": "exit 0 but no InferenceResult JSON"}
        return "pass", run_verdict(doc, res["stderr"])
    if res.get("launchError"):
        # The CLI never ran: a harness problem, not a provider verdict.
        return "harness-error", {"reason": f"could not launch linml: {res['launchError']}"}
    verdict = {"reason": error_reason(res)}
    if CLAIMED_NO_NODES_MARKER in res["stderr"]:
        verdict["claimedNoNodes"] = True
        return "unsupported", verdict
    if host_skip(res["stderr"]):
        return "skip", verdict
    return "fail", verdict


def interpret_compile(res: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if res["timedOut"]:
        return "timeout", {"outcome": "timeout", "reason": "child timed out (possible native hang)"}
    if res["crashed"]:
        return "crash", {"outcome": "crash", "reason": f"child died on signal {-res['exitCode']}"}
    try:
        rows = parse_json_stdout(res["stdout"])
        row = rows[0]
    except (ValueError, IndexError, KeyError, TypeError):
        if res.get("launchError"):
            return "harness-error", {"outcome": "harness-error", "reason": f"could not launch linml: {res['launchError']}"}
        reason = error_reason(res)
        status = "skip" if host_skip(res["stderr"]) else "fail"
        return status, {"outcome": status, "reason": reason}
    success, unsupported = bool(row.get("success")), bool(row.get("unsupported"))
    # Three outcomes, not two: success+unsupported is a passthrough artifact with no
    # compiled nodes, which must never count as "compiled".
    if success and not unsupported:
        outcome, status = "compiled", "pass"
    elif success:
        outcome, status = "passthrough", "unsupported"
    elif unsupported:
        outcome, status = "unsupported", "unsupported"
    else:
        outcome = "failed"
        status = "skip" if _has_host_marker(row.get("detail") or "") else "fail"
    return status, {"outcome": outcome, "success": success, "unsupported": unsupported,
                    "detail": row.get("detail"), "artifactBytes": row.get("artifactBytes"),
                    "durationMs": row.get("durationMs")}


def cache_entries(linml: str, env: dict[str, str]) -> list[dict[str, Any]] | None:
    """Cached artifacts, or None when the probe itself failed (never conflated with empty)."""
    res = run_cli(linml, ["cache", "list", "--json"], env=env, timeout=CACHE_PROBE_TIMEOUT)
    if res["exitCode"] != 0:
        return None
    try:
        return parse_json_stdout(res["stdout"]).get("entries", [])
    except ValueError:
        return None


# ---------------------------------------------------------------- environment


def capture_env(linml: str, out: Path, freeze: dict[str, Any], measured: bool) -> dict[str, Any]:
    def capture(cmd: list[str]) -> str | None:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            return (r.stdout or r.stderr).strip() or None
        except (OSError, subprocess.TimeoutExpired):
            return None

    os_release = None
    try:
        os_release = Path("/etc/os-release").read_text(encoding="utf-8")
    except OSError:
        pass
    repo_root = HERE.parent.parent
    env = {
        "capturedUtc": utc_now(),
        "rehearsal": not measured,
        "freeze": freeze,
        "host": {"uname": platform.uname()._asdict(), "osRelease": os_release, "python": sys.version},
        "gpu": capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "linml": {
            "path": shutil.which(linml) or linml,
            "version": capture([linml, "--version"]),
            "providers": capture([linml, "providers", "list", "--json"]),
        },
        "repo": {
            "sha": capture(["git", "-C", str(repo_root), "rev-parse", "HEAD"]),
            "dirty": bool(capture(["git", "-C", str(repo_root), "status", "--porcelain"])),
        },
    }
    write_json_atomic(out / "env.json", env)
    return env


# ---------------------------------------------------------------- matrix


def plan_cells(models: list[dict[str, Any]], providers: list[str]) -> list[str]:
    cells = []
    for m in models:
        cells.append(cell_id(m["id"], "auto", AUTO_LEG))
        for p in providers:
            cells.extend(cell_id(m["id"], p, leg) for leg in PROVIDER_LEGS)
    return cells


def _gate_signature(verdict: dict[str, Any]) -> tuple:
    return (
        verdict.get("selectedProvider"),
        tuple(sorted(p for p, n in (verdict.get("placements") or {}).items() if n)),
        tuple(f.get("provider") for f in verdict.get("fallbackChain") or []),
    )


def resolve_executable(linml: str) -> str:
    """
    Absolute path of the CLI, resolved in the launch directory. Every child runs from its own
    work directory, so a bare name left for PATH lookup could resolve differently (or not at all)
    there. A name that is not on PATH is an error here, never a per-cell skip.
    """
    if os.sep in linml or (os.altsep and os.altsep in linml):
        return str(Path(linml).resolve())
    found = shutil.which(linml)
    if found is None:
        raise SystemExit(f"cannot find '{linml}' on PATH; pass --linml <path>")
    return str(Path(found).resolve())


class Matrix:
    def __init__(self, linml: str, out: Path, store: Path, repetitions: int, rehearsal: bool, keep_profiles: bool):
        # Children run from per-leg work directories, so every path they receive must be absolute.
        self.linml, self.out, self.store = resolve_executable(linml), out.resolve(), store.resolve()
        self.repetitions, self.rehearsal, self.keep_profiles = repetitions, rehearsal, keep_profiles

    def record(self, model: str, provider: str, leg: str, status: str, *, cache_state: str = "n/a",
               verdict: dict[str, Any] | None = None, runs: list[dict[str, Any]] | None = None,
               extra: dict[str, Any] | None = None) -> dict[str, Any]:
        cid = cell_id(model, provider, leg)
        payload = {
            "schema": CELL_SCHEMA,
            "cellId": cid,
            "model": model,
            "provider": provider,
            "leg": leg,
            "cacheState": cache_state,
            "status": status,
            "verdict": verdict or {},
            "invocations": [
                {k: (tail(v) if k in ("stdout", "stderr") else v) for k, v in r.items()} for r in (runs or [])
            ],
            "rehearsal": self.rehearsal,
            "recordedUtc": utc_now(),
        }
        if extra:
            payload.update(extra)
        write_json_atomic(cell_file(self.out, cid), payload)
        return payload

    def guarded(self, model: str, provider: str, leg: str, fn) -> dict[str, Any]:
        """A harness bug in one cell must never abort the matrix or touch sibling cells."""
        try:
            return fn()
        except Exception as ex:  # noqa: BLE001 - containment is the point
            return self.record(model, provider, leg, "harness-error", verdict={"reason": f"{type(ex).__name__}: {ex}"})

    def workdir(self, model: str, provider: str, leg: str) -> Path:
        d = self.out / "work" / model / provider / leg
        d.mkdir(parents=True, exist_ok=True)
        return d

    def tidy(self, workdir: Path) -> None:
        if self.keep_profiles:
            return
        for f in workdir.glob("onnxruntime_profile_*.json"):
            f.unlink(missing_ok=True)

    def repeated_run(self, args: list[str], env: dict[str, str], timeout: float, workdir: Path):
        runs, statuses, verdicts = [], [], []
        for _ in range(max(1, self.repetitions)):
            res = run_cli(self.linml, args, env=env, timeout=timeout, cwd=workdir)
            status, verdict = interpret_run(res)
            runs.append(res)
            statuses.append(status)
            verdicts.append(verdict)
        self.tidy(workdir)
        # The gates read one verdict per cell, so every repetition must agree on the facts they
        # check (status, selected provider, which EPs ran kernels, fallback chain). A repetition
        # that diverges makes the cell flaky, a failing status that needs triage.
        consistent = len(set(statuses)) == 1 and len({_gate_signature(v) for v in verdicts}) == 1
        status = statuses[0] if consistent else "flaky"
        verdict = dict(verdicts[0])
        if len(verdicts) > 1:
            verdict["repetitionStatuses"] = statuses
            verdict["repetitionVerdicts"] = verdicts
        return status, verdict, runs

    def run_model(self, model: dict[str, Any], providers: list[str], defaults: dict[str, Any]) -> None:
        mid = model["id"]
        timeout = float(model.get("timeoutSeconds", defaults.get("timeoutSeconds", 300)))
        path = model_file(self.store, model)
        inputs_path = self.out / "inputs" / f"{mid}.json"

        def prepare() -> dict[str, Any] | None:
            if not path.exists() or sha256_file(path) != model["sha256"]:
                raise AdmissionError(f"{path} missing or hash mismatch; run 'zoo.py admit' first")
            report = inspect_model(self.linml, path, timeout)
            resolved = resolve_inputs(model, report, defaults)
            write_json_atomic(inputs_path, generate_inputs(model, resolved, int(defaults.get("seed", 0))))
            return None

        try:
            prepare()
        except Exception as ex:  # noqa: BLE001
            reason = f"{type(ex).__name__}: {ex}"
            self.record(mid, "auto", AUTO_LEG, "harness-error", verdict={"reason": reason})
            for p in providers:
                for leg in PROVIDER_LEGS:
                    self.record(mid, p, leg, "harness-error", verdict={"reason": reason})
            return

        inputs_sha = sha256_file(inputs_path)
        run_args = ["run", "--model", str(path), "--inputs", str(inputs_path), "--profile", "--json"]

        def auto_cell():
            env = self.isolated_env(mid, "auto")
            wd = self.workdir(mid, "auto", AUTO_LEG)
            status, verdict, runs = self.repeated_run(run_args, env, timeout, wd)
            return self.record(mid, "auto", AUTO_LEG, status, cache_state="cold", verdict=verdict, runs=runs,
                               extra={"inputsSha256": inputs_sha})

        self.guarded(mid, "auto", AUTO_LEG, auto_cell)
        for p in providers:
            self.run_provider(mid, p, path, run_args, inputs_sha, timeout)

    def isolated_env(self, model: str, provider: str) -> dict[str, str]:
        """Per-(model, provider) cache root, so cold really is cold and the user's cache is untouched."""
        root = self.out / "cache" / model / provider
        root.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["XDG_CACHE_HOME"] = str(root)
        return env

    def run_provider(self, mid: str, p: str, path: Path, run_args: list[str], inputs_sha: str, timeout: float) -> None:
        env = self.isolated_env(mid, p)
        explicit = [*run_args, "--provider", p, "--require-provider"]
        state: dict[str, Any] = {}

        def not_run(leg: str, reason: str) -> dict[str, Any]:
            return self.record(mid, p, leg, "not-run", verdict={"reason": reason})

        def cold():
            # Cold through the shipped cache command, not by deleting directories.
            clear = run_cli(self.linml, ["cache", "clear", "--yes", "--json"], env=env, timeout=CACHE_PROBE_TIMEOUT)
            entries = cache_entries(self.linml, env)
            # Both cases leave the cold state unverified, so neither may produce a "cold" verdict,
            # but they are different problems and are reported as such.
            if entries is None:
                return self.record(mid, p, "run-cold", "harness-error", runs=[clear],
                                   verdict={"reason": "'cache list' failed after 'cache clear'; cold state unverified"})
            if entries:
                return self.record(mid, p, "run-cold", "harness-error", runs=[clear],
                                   verdict={"reason": f"cache still holds {len(entries)} artifact(s) after 'cache clear'"})
            status, verdict, runs = self.repeated_run(explicit, env, timeout, self.workdir(mid, p, "run-cold"))
            return self.record(mid, p, "run-cold", status, cache_state="cold", verdict=verdict, runs=runs,
                               extra={"inputsSha256": inputs_sha})

        # Read the status from the recorded cell, so a harness error caught by guarded() also stops the chain.
        cold_status = self.guarded(mid, p, "run-cold", cold).get("status")
        if cold_status in ("skip", "harness-error"):
            reason = ("provider not applicable on this host (run-cold skipped)" if cold_status == "skip"
                      else "run-cold was a harness error; later legs would have no verified cold baseline")
            for leg in PROVIDER_LEGS[1:]:
                not_run(leg, reason)
            return

        def compile_leg(leg: str, partial: bool):
            args = ["compile", "--model", str(path), "--provider", p, "--json"]
            if partial:
                args.insert(-1, "--allow-partial")
            res = run_cli(self.linml, args, env=env, timeout=timeout, cwd=self.workdir(mid, p, leg))
            status, verdict = interpret_compile(res)
            entries = cache_entries(self.linml, env)
            verdict["cacheEntriesAfter"] = None if entries is None else len(entries)
            state[leg] = verdict.get("outcome")
            return self.record(mid, p, leg, status, verdict=verdict, runs=[res])

        self.guarded(mid, p, "compile-strict", lambda: compile_leg("compile-strict", False))
        if state.get("compile-strict") == "compiled":
            not_run("compile-partial", "strict compile produced an artifact")
        else:
            self.guarded(mid, p, "compile-partial", lambda: compile_leg("compile-partial", True))

        produced = state.get("compile-strict") == "compiled" or state.get("compile-partial") in ("compiled", "passthrough")
        if not produced:
            not_run("run-warm", "no compile leg produced an artifact")
            return

        def warm():
            entries = cache_entries(self.linml, env)
            status, verdict, runs = self.repeated_run(explicit, env, timeout, self.workdir(mid, p, "run-warm"))
            verdict["cacheEntriesBefore"] = None if entries is None else len(entries)
            verdict["artifactSource"] = "compile-strict" if state.get("compile-strict") == "compiled" else "compile-partial"
            return self.record(mid, p, "run-warm", status, cache_state="warm", verdict=verdict, runs=runs,
                               extra={"inputsSha256": inputs_sha})

        self.guarded(mid, p, "run-warm", warm)


# ---------------------------------------------------------------- gates


def load_cells(out: Path) -> dict[str, dict[str, Any]]:
    cells = {}
    for f in sorted((out / "cells").glob("*.json")):
        try:
            c = load_json(f)
            cells[c["cellId"]] = c
        except (json.JSONDecodeError, KeyError, OSError):
            continue
    return cells


VIOLATION_GATES = ("verdictTruthfulness", "placementHonesty", "selectionCorrectness", "noSilentDegradation")


def _verdict(c: dict[str, Any] | None) -> dict[str, Any]:
    return (c or {}).get("verdict", {})


def _status(c: dict[str, Any] | None) -> str | None:
    return (c or {}).get("status")


def cpu_kernels(c: dict[str, Any] | None) -> int:
    return _verdict(c).get("placements", {}).get(CPU_EP, 0)


def placement_observable(c: dict[str, Any] | None) -> bool:
    return bool(_verdict(c).get("placementObservable"))


def nominal_only(c: dict[str, Any] | None, ep: str) -> bool:
    """Selected in name only: the profile shows kernels, and none ran on the selected EP.
    Kernels on some other provider (CUDA, say) do not rescue a TensorRT selection."""
    placements = _verdict(c).get("placements", {})
    return placement_observable(c) and placements.get(ep, 0) == 0


class GateEvaluator:
    """Applies the thresholds.json gates to one results directory."""

    def __init__(self, out: Path, thresholds: dict[str, Any], triage: dict[str, Any]):
        self.planned: list[str] = load_json(out / "plan.json")["cells"]
        self.cells = load_cells(out)
        self.cfg = thresholds["gates"]
        self.entries = (triage or {}).get("entries", {})
        self.models = list(dict.fromkeys(cid.split("/")[0] for cid in self.planned))
        self.providers = list(dict.fromkeys(
            cid.split("/")[1] for cid in self.planned if cid.split("/")[1] != "auto"))
        unknown = sorted(set(self.providers) - set(EP_NAMES))
        if unknown:
            raise ValueError(f"plan.json names unknown provider(s): {', '.join(unknown)}")
        self.violations: dict[str, list[dict[str, Any]]] = {g: [] for g in VIOLATION_GATES}
        self.info: list[str] = []

    def get(self, model: str, provider: str, leg: str) -> dict[str, Any] | None:
        return self.cells.get(cell_id(model, provider, leg))

    def waived(self, vid: str) -> bool:
        t = self.entries.get(vid) or {}
        return bool(t.get("reclassify")) and bool(str(t.get("evidence", "")).strip())

    def violate(self, gate: str, model: str, provider: str, detail: str, leg: str | None = None) -> None:
        vid = f"gate:{gate}:{model}/{provider}" + (f"/{leg}" if leg else "")
        self.violations[gate].append({"id": vid, "detail": detail, "waived": self.waived(vid)})

    # -- per (model, provider)

    def check_compile_truth(self, m: str, p: str) -> None:
        cold, warm = self.get(m, p, "run-cold"), self.get(m, p, "run-warm")
        outcome = _verdict(self.get(m, p, "compile-strict")).get("outcome")
        if outcome == "compiled" and _status(warm) != "pass":
            self.violate("verdictTruthfulness", m, p,
                         f"strict compile produced an artifact but the warm run is {_status(warm) or 'missing'}")
        if p == "cpu":
            return
        if (outcome == "failed" and _status(cold) == "pass"
                and placement_observable(cold) and cpu_kernels(cold) == 0):
            self.violate("verdictTruthfulness", m, p,
                         "strict compile failed although the cold run placed every kernel on the provider")
        # An unobservable warm run is caught by check_degradation (no placement evidence), not here.
        if outcome == "compiled" and _status(warm) == "pass" and cpu_kernels(warm) > 0:
            self.violate("placementHonesty", m, p,
                         f"strict compile reported compiled, warm run placed {cpu_kernels(warm)} kernel(s) on CPU")

    def check_degradation(self, m: str, p: str) -> None:
        ep = EP_NAMES[p]
        for leg in ("run-cold", "run-warm"):
            c = self.get(m, p, leg)
            if _status(c) != "pass":
                continue
            v = _verdict(c)
            chain = v.get("fallbackChain") or []
            if v.get("selectedProvider") != ep or chain:
                self.violate("noSilentDegradation", m, p,
                             f"{leg} with --require-provider selected {v.get('selectedProvider')} "
                             f"(fallback chain: {len(chain)} step(s))", leg)
            elif p != "cpu" and not placement_observable(c):
                # Missing evidence is not a pass: nothing shows the provider executed anything.
                self.violate("noSilentDegradation", m, p,
                             f"{leg} recorded no profiled kernel placements, so it cannot show that "
                             f"{ep} executed anything", leg)
            elif p != "cpu" and nominal_only(c, ep):
                self.violate("noSilentDegradation", m, p,
                             f"{leg} reports {ep} selected but ran no kernel on it "
                             f"({cpu_kernels(c)} kernel(s) on CPU)", leg)

    # -- zero-config

    def check_auto(self, m: str) -> None:
        auto = self.get(m, "auto", AUTO_LEG)
        if auto is None:
            return
        ready = [p for p in self.providers if _status(self.get(m, p, "run-cold")) == "pass"]
        if _status(auto) != "pass":
            if ready:
                self.violate("selectionCorrectness", m, "auto",
                             f"zero-config run is {_status(auto)} while explicit run(s) passed: {', '.join(ready)}")
            return
        self.check_auto_rejections(m, auto, ready)
        sel = self.check_auto_nominal(m, auto, ready)
        self.info.append(f"{m}: zero-config selected {sel or _verdict(auto).get('selectedProvider')}; "
                         f"explicitly ready: {', '.join(ready) or 'none'}")

    def check_auto_rejections(self, m: str, auto: dict[str, Any], ready: list[str]) -> None:
        for step in _verdict(auto).get("fallbackChain") or []:
            short = EP_SHORT.get(step.get("provider"))
            if short in ready:
                self.violate("selectionCorrectness", m, "auto",
                             f"zero-config rejected {short} ({step.get('reason')}) but its explicit run passed")

    def check_auto_nominal(self, m: str, auto: dict[str, Any], ready: list[str]) -> str | None:
        """Flags an accelerator zero-config selected that then ran no kernel; returns its short name."""
        selected_ep = _verdict(auto).get("selectedProvider")
        sel = EP_SHORT.get(selected_ep)
        if sel in (None, "cpu"):
            return sel
        if not placement_observable(auto):
            self.violate("selectionCorrectness", m, "auto",
                         f"zero-config selected {sel} but recorded no profiled kernel placements, "
                         "so it cannot show that the provider executed anything")
            return sel
        if not nominal_only(auto, selected_ep):
            return sel
        really_ran = [p for p in ready if p not in ("cpu", sel)
                      and not nominal_only(self.get(m, p, "run-cold"), EP_NAMES[p])]
        self.violate("selectionCorrectness", m, "auto",
                     f"zero-config selected {sel} but ran no kernel on it ({cpu_kernels(auto)} on CPU); "
                     f"accelerators that did execute: {', '.join(really_ran) or 'none'}")
        return sel

    # -- run-wide gates

    def survivability(self, recorded: list[str]) -> dict[str, Any]:
        harness_errors = sorted(cid for cid in recorded if self.cells[cid].get("status") == "harness-error")
        frac = len(recorded) / len(self.planned) if self.planned else 1.0
        return {
            "pass": frac >= self.cfg["harnessSurvivability"]["minRecordedFraction"] and not harness_errors,
            "planned": len(self.planned), "recorded": len(recorded),
            "missing": sorted(set(self.planned) - set(recorded)), "harnessErrors": harness_errors,
        }

    def classification_problem(self, item: str, allowed: set[str]) -> tuple[str | None, bool]:
        """(problem or None, is_unknown) for one item that needs a triage class."""
        t = self.entries.get(item)
        if not t:
            return "unclassified", False
        cls = t.get("class")
        if cls not in allowed:
            return f"{item}: class {cls!r} not allowed", False
        if cls == "unknown":
            ok = str(t.get("justification", "")).strip()
            return (None if ok else f"{item}: 'unknown' needs a justification"), True
        if not str(t.get("evidence", "")).strip():
            return f"{item}: class {cls} needs evidence (minimal repro or upstream link)", False
        return None, False

    def classification(self, recorded: list[str]) -> dict[str, Any]:
        cfg = self.cfg["failureClassification"]
        allowed = set(cfg["allowedClasses"])
        # A waiver is itself a triage entry, so waived violations are classified through it too.
        needs = [cid for cid in recorded if self.cells[cid].get("status") in FAILING_STATUSES]
        needs += [v["id"] for vs in self.violations.values() for v in vs]
        unclassified, invalid, unknown = [], [], 0
        for item in needs:
            problem, is_unknown = self.classification_problem(item, allowed)
            unknown += is_unknown
            if problem == "unclassified":
                unclassified.append(item)
            elif problem:
                invalid.append(problem)
        unknown_frac = unknown / len(needs) if needs else 0.0
        return {
            "pass": not unclassified and not invalid and unknown_frac <= cfg["maxUnknownFraction"],
            "needing": len(needs), "unclassified": unclassified,
            "invalid": invalid, "unknownFraction": round(unknown_frac, 4),
        }

    def run(self) -> dict[str, Any]:
        for m in self.models:
            for p in self.providers:
                self.check_compile_truth(m, p)
                self.check_degradation(m, p)
            self.check_auto(m)
        recorded = [cid for cid in self.planned if cid in self.cells]
        gates = {"harnessSurvivability": self.survivability(recorded),
                 "failureClassification": self.classification(recorded)}
        for gate, vs in self.violations.items():
            unwaived = sum(1 for v in vs if not v["waived"])
            gates[gate] = {"pass": unwaived <= self.cfg[gate]["maxUnwaivedViolations"],
                           "violations": vs, "unwaived": unwaived}
        statuses: dict[str, int] = {}
        for cid in recorded:
            s = self.cells[cid].get("status", "?")
            statuses[s] = statuses.get(s, 0) + 1
        return {
            "evaluatedUtc": utc_now(),
            "rehearsal": not recorded or any(self.cells[c].get("rehearsal", True) for c in recorded),
            "pass": all(g["pass"] for g in gates.values()),
            "statusCounts": statuses,
            "gates": gates,
            "info": self.info,
        }


def evaluate(out: Path, thresholds: dict[str, Any], triage: dict[str, Any]) -> dict[str, Any]:
    return GateEvaluator(out, thresholds, triage).run()


# ---------------------------------------------------------------- commands


def check_manifest_fields(model: dict[str, Any]) -> None:
    for field in ("license", "coverage", "exporter"):
        if not str(model.get(field, "")).strip():
            raise AdmissionError(f"manifest field '{field}' is empty")
    if not model.get("axes"):
        raise AdmissionError("manifest field 'axes' is empty")


def observed_facts(report: dict[str, Any], resolved: list[dict[str, Any]]) -> dict[str, Any]:
    graph = report.get("graph") or {}
    producer = " ".join(filter(None, [report.get("producerName"), report.get("producerVersion")]))
    return {
        "opsetImports": report.get("opsetImports"),
        "irVersion": report.get("irVersion"),
        "producer": producer or None,
        "nodeCount": graph.get("nodeCount"),
        "operatorCount": len(graph.get("operators") or []),
        "inputs": resolved,
    }


def admit_one(model: dict[str, Any], store: Path, linml: str | None, defaults: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {"pass": False, "checks": {}}
    try:
        check_manifest_fields(model)
        fetched = fetch(model, store)
        entry["checks"]["hash"] = "ok"
        entry["path"] = fetched["path"]
        entry["checks"]["inputs"] = "skipped (no --linml)"
        if linml:
            report = inspect_model(linml, Path(fetched["path"]), float(model.get("timeoutSeconds", 300)))
            entry["observed"] = observed_facts(report, resolve_inputs(model, report, defaults))
            entry["checks"]["inputs"] = "ok"
        entry["pass"] = True
    except (AdmissionError, OSError, ValueError) as ex:
        entry["error"] = str(ex)
    return entry


def cmd_admit(args: argparse.Namespace) -> int:
    corpus = load_corpus()
    store = (Path(args.store) if args.store else default_store()).resolve()
    defaults = corpus.get("defaults", {})
    report: dict[str, Any] = {"admittedUtc": utc_now(), "store": str(store), "models": {}}
    failures = 0
    for m in select_models(corpus, args.only):
        entry = admit_one(m, store, args.linml, defaults)
        failures += 0 if entry["pass"] else 1
        report["models"][m["id"]] = entry
        print(f"{m['id']:<28} {'admitted' if entry['pass'] else 'REJECTED: ' + entry.get('error', '')}")
    if args.out:
        write_json_atomic(Path(args.out), report)
    return 1 if failures else 0


def cmd_run(args: argparse.Namespace) -> int:
    corpus, thresholds = load_corpus(), load_json(THRESHOLDS_PATH)
    freeze = freeze_state()
    if args.measured and not freeze["frozen"]:
        print(f"refusing --measured: not frozen ({freeze['reason']})", file=sys.stderr)
        return 2
    out = Path(args.out).resolve()
    if (out / "plan.json").exists():
        print(f"{out} already holds a run; use a fresh directory", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    # The thresholds this run is judged by travel with its results (see cmd_gate).
    shutil.copyfile(THRESHOLDS_PATH, out / "thresholds.json")
    store = (Path(args.store) if args.store else default_store()).resolve()
    models = select_models(corpus, args.only)
    providers = args.providers.split(",") if args.providers else thresholds["providers"]
    unknown = sorted(set(providers) - set(EP_NAMES))
    if unknown:
        print(f"unknown provider(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    rehearsal = not args.measured
    # Plan first: survivability is measured against this list even if the harness dies.
    write_json_atomic(out / "plan.json", {"cells": plan_cells(models, providers), "providers": providers,
                                          "models": [m["id"] for m in models], "rehearsal": rehearsal})
    capture_env(resolve_executable(args.linml), out, freeze, args.measured)
    if rehearsal:
        print(f"REHEARSAL run (not evidence): {freeze['reason'] or 'measured flag not given'}")

    matrix = Matrix(args.linml, out, store, int(thresholds.get("repetitions", 1)), rehearsal, args.keep_profiles)
    for m in models:
        print(f"== {m['id']}", flush=True)
        matrix.run_model(m, providers, corpus.get("defaults", {}))
    if not args.keep_cache:
        shutil.rmtree(out / "cache", ignore_errors=True)
    print(f"cells written to {out / 'cells'}; evaluate with: zoo.py gate {out}")
    return 0


def thresholds_for(out: Path) -> dict[str, Any]:
    """
    Measured results are judged only by the thresholds frozen with them: the snapshot taken at
    run time, which must still match the freeze hash recorded in env.json. Rehearsal results
    may be re-gated against the current thresholds freely.
    """
    env_path = out / "env.json"
    if not env_path.exists():
        raise ValueError("env.json is missing, so the results cannot be classified as rehearsal or measured")
    env = load_json(env_path)
    if not isinstance(env.get("rehearsal"), bool):
        raise ValueError("env.json has no boolean 'rehearsal' field")
    if env["rehearsal"]:
        return load_json(THRESHOLDS_PATH)
    snapshot = out / "thresholds.json"
    frozen = (env.get("freeze") or {}).get("hashes", {}).get("thresholds.json")
    if not snapshot.exists() or not frozen or sha256_file(snapshot) != frozen:
        raise ValueError("measured results must be gated with their frozen thresholds; "
                         "the run's thresholds.json snapshot is missing or does not match the freeze hash")
    return load_json(snapshot)


def cmd_gate(args: argparse.Namespace) -> int:
    out = Path(args.results).resolve()
    triage = load_json(Path(args.triage)) if args.triage else {}
    try:
        result = evaluate(out, thresholds_for(out), triage)
    except ValueError as ex:
        print(f"cannot evaluate {out}: {ex}", file=sys.stderr)
        return 2
    write_json_atomic(out / "gates.json", result)
    if result["rehearsal"]:
        print("REHEARSAL results: not evidence for the compatibility matrix")
    print("status counts: " + ", ".join(f"{k}={v}" for k, v in sorted(result["statusCounts"].items())))
    for name, g in result["gates"].items():
        extra = ""
        if "unwaived" in g:
            extra = f" ({g['unwaived']} unwaived violation(s))"
        elif name == "harnessSurvivability":
            extra = f" ({g['recorded']}/{g['planned']} recorded, {len(g['harnessErrors'])} harness error(s))"
        elif name == "failureClassification":
            extra = f" ({len(g['unclassified'])} unclassified of {g['needing']}, {len(g['invalid'])} invalid)"
        print(f"{'PASS' if g['pass'] else 'FAIL'}  {name}{extra}")
    for line in result["info"]:
        print(f"info: {line}")
    return 0 if result["pass"] else 1


def cmd_freeze(args: argparse.Namespace) -> int:
    payload = {
        "frozenUtc": utc_now(),
        "frozenBy": args.by,
        "hashes": freeze_hashes(),
        "note": "Runs are measured evidence only while these hashes match. Changing any pinned file un-freezes the program.",
    }
    write_json_atomic(FREEZE_PATH, payload)
    print(f"wrote {FREEZE_PATH}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("admit", help="fetch, verify and admission-check corpus models")
    a.add_argument("--only", nargs="*")
    a.add_argument("--store")
    a.add_argument("--linml", help="linml executable; enables the inspect-based input checks")
    a.add_argument("--out", help="write the admission report here")
    a.set_defaults(fn=cmd_admit)

    r = sub.add_parser("run", help="execute the verification matrix")
    r.add_argument("--linml", default=os.environ.get("LINML", "linml"))
    r.add_argument("--out", required=True, help="fresh results directory")
    r.add_argument("--store")
    r.add_argument("--only", nargs="*")
    r.add_argument("--providers", help="comma-separated subset of thresholds.json providers")
    r.add_argument("--measured", action="store_true", help="measured run; requires a matching freeze.json")
    r.add_argument("--keep-profiles", action="store_true")
    r.add_argument("--keep-cache", action="store_true")
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("gate", help="evaluate results against thresholds.json")
    g.add_argument("results")
    g.add_argument("--triage", help="triage.json mapping cell/violation ids to classifications")
    g.set_defaults(fn=cmd_gate)

    f = sub.add_parser("freeze", help="pin corpus, thresholds and harness hashes")
    f.add_argument("--by", required=True, help="who approved the freeze")
    f.set_defaults(fn=cmd_freeze)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
