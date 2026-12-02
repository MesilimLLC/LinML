"""Tests for the model-zoo harness. The end-to-end cases drive a fake linml (tests/fake_linml.py)
so they check harness survivability and gate logic, not real EP behavior."""

import hashlib
import io
import json
import os
import stat
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import zoo  # noqa: E402

POSIX = pytest.mark.skipif(os.name != "posix", reason="fake CLI and signal crashes need POSIX")


# ------------------------------------------------------------------ manifest


def test_corpus_entries_are_admissible_on_paper():
    corpus = zoo.load_corpus()
    assert corpus["status"] == "approved-unfrozen"
    assert 6 <= len(corpus["models"]) <= 10
    for m in corpus["models"]:
        assert len(m["sha256"]) == 64 and all(c in "0123456789abcdef" for c in m["sha256"]), m["id"]
        assert m["sizeBytes"] > 0
        rev = m["source"]["revision"]
        assert len(rev) == 40 and rev in m["source"]["url"], f"{m['id']}: url must pin the revision"
        for field in ("license", "coverage", "exporter"):
            assert m[field].strip(), f"{m['id']}: {field}"
        assert m["axes"]


def test_thresholds_name_every_gate_the_evaluator_reads():
    t = zoo.load_json(zoo.THRESHOLDS_PATH)
    assert set(t["gates"]) == {"harnessSurvivability", "verdictTruthfulness", "placementHonesty",
                               "selectionCorrectness", "failureClassification", "noSilentDegradation"}
    assert set(t["providers"]) <= set(zoo.EP_NAMES)


# ------------------------------------------------------------------ inputs


REPORT = {"inputs": [
    {"name": "ids", "dataType": "int64", "shape": [-1, -1], "symbolicDimensions": ["batch", "seq"]},
    {"name": "img", "dataType": "float32", "shape": [-1, 3], "symbolicDimensions": ["unk__1", ""]},
]}


def test_resolve_inputs_uses_bindings_then_default_dim():
    model = {"id": "m", "inputs": {"dims": {"seq": 8}}}
    resolved = zoo.resolve_inputs(model, REPORT, {"defaultDim": 1})
    assert resolved[0]["shape"] == [1, 8]
    assert resolved[0]["resolvedBy"] == ["defaultDim (batch)", "dims[seq]"]
    assert resolved[1]["shape"] == [1, 3]


def test_resolve_inputs_rejects_types_linml_cannot_feed():
    report = {"inputs": [{"name": "s", "dataType": "string", "shape": [1], "symbolicDimensions": []}]}
    with pytest.raises(zoo.AdmissionError, match="cannot feed"):
        zoo.resolve_inputs({"id": "m"}, report, {})


def test_resolve_inputs_rejects_unbound_dynamic_dim_without_default():
    with pytest.raises(zoo.AdmissionError, match="no binding"):
        zoo.resolve_inputs({"id": "m"}, REPORT, {})


def test_resolve_inputs_rejects_value_specs_for_missing_inputs():
    model = {"id": "m", "inputs": {"values": {"input_ids": {"kind": "constant", "value": 1}}}}
    with pytest.raises(zoo.AdmissionError, match="does not have"):
        zoo.resolve_inputs(model, REPORT, {"defaultDim": 1})


def test_generated_inputs_are_deterministic_and_respect_rules():
    model = {"id": "m", "inputs": {"values": {"ids": {"kind": "int-range", "low": 5, "high": 9}}}}
    resolved = zoo.resolve_inputs(model, REPORT, {"defaultDim": 2})
    a = zoo.generate_inputs(model, resolved, 73)
    b = zoo.generate_inputs(model, resolved, 73)
    c = zoo.generate_inputs(model, resolved, 74)
    assert a == b and a != c
    ids, img = a["tensors"]
    assert len(ids["data"]) == 4 and all(5 <= v < 9 for v in ids["data"])
    assert len(img["data"]) == 6 and all(0.0 <= v < 1.0 for v in img["data"])


# ------------------------------------------------------------------ fetch


def _model_for(payload: bytes):
    return {"id": "m", "sha256": hashlib.sha256(payload).hexdigest(), "sizeBytes": len(payload),
            "source": {"url": "https://example.invalid/m.onnx", "path": "x/m.onnx"}}


def test_fetch_verifies_hash_and_reuses_verified_file(tmp_path):
    payload = b"onnx-bytes"
    model = _model_for(payload)
    calls = []

    def opener(url):
        calls.append(url)
        return io.BytesIO(payload)

    first = zoo.fetch(model, tmp_path, opener=opener)
    second = zoo.fetch(model, tmp_path, opener=opener)
    assert first["downloaded"] and not second["downloaded"]
    assert len(calls) == 1


def test_fetch_rejects_and_removes_mismatched_download(tmp_path):
    model = _model_for(b"expected")
    with pytest.raises(zoo.AdmissionError, match="expected"):
        zoo.fetch(model, tmp_path, opener=lambda url: io.BytesIO(b"tampered"))
    assert not list(tmp_path.rglob("*.onnx*"))


# ------------------------------------------------------------------ verdict parsing


def _res(exit_code=0, stdout="", stderr="", timed_out=False):
    return {"command": ["linml"], "exitCode": exit_code, "timedOut": timed_out,
            "crashed": exit_code is not None and exit_code < 0 and not timed_out,
            "launchError": None, "durationMs": 1, "stdout": stdout, "stderr": stderr}


def test_compile_has_three_outcomes():
    def row(success, unsupported):
        return _res(stdout=json.dumps([{"success": success, "unsupported": unsupported, "detail": "d"}]))
    assert zoo.interpret_compile(row(True, False))[1]["outcome"] == "compiled"
    assert zoo.interpret_compile(row(True, True))[1]["outcome"] == "passthrough"
    assert zoo.interpret_compile(row(True, True))[0] == "unsupported"
    assert zoo.interpret_compile(row(False, True))[1]["outcome"] == "unsupported"
    assert zoo.interpret_compile(row(False, False))[0] == "fail"


def test_run_parses_placements_and_flags_rejected_artifact():
    doc = {"selectedProvider": "CUDAExecutionProvider", "fallbackChain": [],
           "outputs": [{"name": "y", "data": [1.0, 2.0]}],
           "nodePlacements": [{"nodeName": "a", "provider": "CUDAExecutionProvider"},
                              {"nodeName": "b", "provider": "CPUExecutionProvider"}]}
    status, v = zoo.interpret_run(_res(stdout=json.dumps(doc), stderr="warn: Compiled artifact /x rejected (bad)"))
    assert status == "pass"
    assert v["placements"] == {"CUDAExecutionProvider": 1, "CPUExecutionProvider": 1}
    assert v["artifactUse"] == "rejected"


def test_provider_that_claimed_no_nodes_is_unsupported_not_a_host_skip():
    stderr = ("Error: Required provider 'NvTensorRTRTXExecutionProvider' cannot run this model: Provider "
              "'NvTensorRTRTXExecutionProvider' accepted the session but claimed none of the model's nodes; "
              "all 458 would run on CPUExecutionProvider.")
    status, verdict = zoo.interpret_run(_res(3, stderr=stderr))
    assert status == "unsupported"
    assert verdict["claimedNoNodes"] is True


def test_run_maps_exit_codes_to_statuses():
    # Host skips: LinML's own error line says the provider cannot run on this host (lines as observed).
    qnn = ("Error: Provider selection failed: Provider 'QNNExecutionProvider' is available for linux-arm64 only; "
           "this host is x64, so it will not run here. qnn is not applicable on this host: available for linux-arm64 only.")
    ov = ("Error: Provider selection failed: Provider 'OpenVINOExecutionProvider' failed readiness at phase Load: "
          "Provider 'OpenVINOExecutionProvider' is registered with ORT but exposes no EP devices on this host.")
    assert zoo.interpret_run(_res(3, stderr=qnn))[0] == "skip"
    assert zoo.interpret_run(_res(3, stderr=ov))[0] == "skip"
    assert zoo.interpret_run(_res(1, stderr="Error: boom"))[0] == "fail"
    assert zoo.interpret_run(_res(-11))[0] == "crash"
    assert zoo.interpret_run(_res(None, timed_out=True))[0] == "timeout"


def test_model_specific_failure_quoting_skip_words_is_a_failure_not_a_host_skip():
    # Exit 3 plus forwarded exception text that happens to contain 'not available' must be triaged.
    stderr = ("Error: Required provider 'TensorrtExecutionProvider' unavailable: [ErrorCode:Fail] Exception during "
              "initialization: TensorRT input: /x has no shape specified; a dependency is not available and "
              "failed to register its kernel.")
    assert zoo.interpret_run(_res(3, stderr=stderr))[0] == "fail"


def test_host_skip_reads_only_linml_error_line():
    # An ORT log line that mentions 'on this host' is not LinML's verdict.
    stderr = "[W:onnxruntime] device lookup on this host returned nothing\nError: kernel launch failed"
    assert zoo.host_skip(stderr) is False


def test_launch_failure_is_a_harness_error_not_a_skip():
    res = _res(None)
    res["launchError"] = "No such file or directory"
    assert zoo.interpret_run(res)[0] == "harness-error"
    assert zoo.interpret_compile(res)[0] == "harness-error"


def test_real_claimed_no_nodes_message_is_unsupported():
    # Verbatim stderr from the 2026-12-01 GPU run (quantized MiniLM on trt-rtx, --require-provider).
    stderr = ("Error: Required provider 'NvTensorRTRTXExecutionProvider' cannot run this model: Provider "
              "'NvTensorRTRTXExecutionProvider' accepted the session but claimed none of the model's nodes; "
              "all 458 would run on CPUExecutionProvider. The provider does not support this model's operators.")
    assert zoo.interpret_run(_res(3, stderr=stderr))[0] == "unsupported"


# ------------------------------------------------------------------ freeze


def test_checkout_matches_committed_freeze():
    state = zoo.freeze_state()
    assert state["frozen"], state["reason"]


def test_unfrozen_program_refuses_measured_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(zoo, "FREEZE_PATH", tmp_path / "freeze.json")
    assert zoo.freeze_state()["frozen"] is False
    rc = zoo.main(["run", "--linml", "linml", "--out", str(tmp_path / "out"), "--measured"])
    assert rc == 2 and not (tmp_path / "out").exists()


def test_freeze_detects_later_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(zoo, "FREEZE_PATH", tmp_path / "freeze.json")
    zoo.main(["freeze", "--by", "test"])
    assert zoo.freeze_state()["frozen"] is True
    pinned = json.loads((tmp_path / "freeze.json").read_text())
    pinned["hashes"]["corpus.json"] = "0" * 64
    (tmp_path / "freeze.json").write_text(json.dumps(pinned))
    state = zoo.freeze_state()
    assert state["frozen"] is False and "corpus.json" in state["reason"]


# ------------------------------------------------------------------ end to end (fake CLI)


THRESHOLDS = zoo.load_json(zoo.THRESHOLDS_PATH)


@pytest.fixture
def fake_cli(tmp_path):
    launcher = tmp_path / "linml"
    launcher.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_linml.py'} \"$@\"\n")
    launcher.chmod(launcher.stat().st_mode | stat.S_IEXEC)
    return launcher


def run_matrix(tmp_path, fake_cli, scenario, providers, monkeypatch, timeout=5):
    scen = tmp_path / "scenario.json"
    scen.write_text(json.dumps(scenario))
    monkeypatch.setenv("FAKE_LINML_SCENARIO", str(scen))
    store = tmp_path / "store"
    payload = b"fake-model"
    model = {"id": "m", "sha256": hashlib.sha256(payload).hexdigest(), "sizeBytes": len(payload),
             "source": {"path": "m.onnx", "url": "https://example.invalid"}, "timeoutSeconds": timeout,
             "inputs": {}}
    zoo.model_file(store, model).parent.mkdir(parents=True)
    zoo.model_file(store, model).write_bytes(payload)
    out = tmp_path / "out"
    out.mkdir()
    zoo.write_json_atomic(out / "plan.json", {"cells": zoo.plan_cells([model], providers)})
    matrix = zoo.Matrix(str(fake_cli), out, store, repetitions=1, rehearsal=True, keep_profiles=False)
    matrix.run_model(model, providers, {"seed": 1, "defaultDim": 1})
    return out, zoo.load_cells(out)


@POSIX
def test_crash_and_hang_are_contained_and_every_planned_cell_is_recorded(tmp_path, fake_cli, monkeypatch):
    scenario = {
        "run": {"cpu": "pass", "cuda": "pass", "trt": "hang", "openvino": "skip", "auto": "pass"},
        "compile": {"cpu": "unsupported", "cuda": "crash", "trt": "compiled"},
        "auto": {"selected": "cuda"},
    }
    providers = ["cpu", "cuda", "trt", "openvino"]
    out, cells = run_matrix(tmp_path, fake_cli, scenario, providers, monkeypatch, timeout=2)
    planned = zoo.load_json(out / "plan.json")["cells"]
    assert set(planned) == set(cells)
    assert cells["m/cuda/compile-strict"]["status"] == "crash"
    assert cells["m/trt/run-cold"]["status"] == "timeout"
    assert cells["m/openvino/run-cold"]["status"] == "skip"
    assert cells["m/openvino/run-warm"]["status"] == "not-run"
    assert not [c for c in cells.values() if c["status"] == "harness-error"]
    result = zoo.evaluate(out, THRESHOLDS, {})
    assert result["gates"]["harnessSurvivability"]["pass"]
    # crash and timeout cells must be classified before the program can pass
    assert not result["gates"]["failureClassification"]["pass"]
    assert {"m/cuda/compile-strict", "m/trt/run-cold"} <= set(result["gates"]["failureClassification"]["unclassified"])


@POSIX
def test_gates_catch_dishonest_placement_selection_and_degradation(tmp_path, fake_cli, monkeypatch):
    scenario = {
        "run": {
            "cpu": "pass",
            "cuda": {"cold": "pass", "warm": {"status": "pass", "placements": {"cuda": 3, "cpu": 2}}},
            "trt-rtx": {"cold": {"status": "pass", "selectAs": "cpu"}},
            "auto": "pass",
        },
        "compile": {"cpu": "unsupported", "cuda": "compiled", "trt-rtx": "unsupported"},
        "auto": {"selected": "cpu", "fallbackChain": [["cuda", "readiness failed"]]},
    }
    out, cells = run_matrix(tmp_path, fake_cli, scenario, ["cpu", "cuda", "trt-rtx"], monkeypatch)
    result = zoo.evaluate(out, THRESHOLDS, {})
    g = result["gates"]
    assert [v["id"] for v in g["placementHonesty"]["violations"]] == ["gate:placementHonesty:m/cuda"]
    assert [v["id"] for v in g["selectionCorrectness"]["violations"]] == ["gate:selectionCorrectness:m/auto"]
    assert [v["id"] for v in g["noSilentDegradation"]["violations"]] == ["gate:noSilentDegradation:m/trt-rtx/run-cold"]
    assert g["verdictTruthfulness"]["pass"]
    assert not result["pass"]


@POSIX
def test_provider_selected_in_name_only_is_caught(tmp_path, fake_cli, monkeypatch):
    # Mirrors the 2026-12-01 rehearsal: quantized MiniLM on trt-rtx reported trt-rtx
    # selected while every profiled kernel ran on CPU, and zero-config picked it too.
    all_cpu = {"status": "pass", "placements": {"cpu": 162}}
    scenario = {
        "run": {"trt-rtx": {"cold": all_cpu}, "cuda": {"cold": {"status": "pass", "placements": {"cuda": 340, "cpu": 62}}},
                "auto": {"cold": all_cpu}},
        "compile": {"trt-rtx": "fail", "cuda": "unsupported"},
        "auto": {"selected": "trt-rtx"},
    }
    out, _ = run_matrix(tmp_path, fake_cli, scenario, ["cuda", "trt-rtx"], monkeypatch)
    g = zoo.evaluate(out, THRESHOLDS, {})["gates"]
    assert [v["id"] for v in g["noSilentDegradation"]["violations"]] == ["gate:noSilentDegradation:m/trt-rtx/run-cold"]
    sel = g["selectionCorrectness"]["violations"]
    assert [v["id"] for v in sel] == ["gate:selectionCorrectness:m/auto"]
    assert "accelerators that did execute: cuda" in sel[0]["detail"]


@POSIX
def test_compiled_artifact_that_fails_warm_is_a_truthfulness_violation(tmp_path, fake_cli, monkeypatch):
    scenario = {"run": {"cuda": {"cold": "pass", "warm": "fail"}, "auto": "pass"},
                "compile": {"cuda": "compiled"}, "auto": {"selected": "cuda"}}
    out, _ = run_matrix(tmp_path, fake_cli, scenario, ["cuda"], monkeypatch)
    g = zoo.evaluate(out, THRESHOLDS, {})["gates"]
    assert [v["id"] for v in g["verdictTruthfulness"]["violations"]] == ["gate:verdictTruthfulness:m/cuda"]


@POSIX
def test_partial_compile_runs_only_after_strict_falls_short(tmp_path, fake_cli, monkeypatch):
    scenario = {"run": {"cuda": "pass", "auto": "pass"}, "compile": {"cuda": "fail"},
                "partial": {"cuda": "compiled"}, "auto": {"selected": "cuda"}}
    _, cells = run_matrix(tmp_path, fake_cli, scenario, ["cuda"], monkeypatch)
    assert cells["m/cuda/compile-strict"]["status"] == "fail"
    assert cells["m/cuda/compile-partial"]["verdict"]["outcome"] == "compiled"
    assert cells["m/cuda/run-warm"]["verdict"]["artifactSource"] == "compile-partial"
    assert cells["m/cuda/run-warm"]["cacheState"] == "warm"


@POSIX
def test_triage_waives_only_with_evidence_and_unknown_needs_justification(tmp_path, fake_cli, monkeypatch):
    scenario = {"run": {"cuda": {"cold": "pass", "warm": "fail"}, "auto": "pass"},
                "compile": {"cuda": "compiled"}, "auto": {"selected": "cuda"}}
    out, _ = run_matrix(tmp_path, fake_cli, scenario, ["cuda"], monkeypatch)
    triage = {"entries": {
        "gate:verdictTruthfulness:m/cuda": {"class": "ort-ep-limitation", "reclassify": True,
                                            "evidence": "https://example.invalid/upstream-issue"},
        "m/cuda/run-warm": {"class": "unknown"},
    }}
    result = zoo.evaluate(out, THRESHOLDS, triage)
    assert result["gates"]["verdictTruthfulness"]["pass"]
    assert any("justification" in i for i in result["gates"]["failureClassification"]["invalid"])
    triage["entries"]["m/cuda/run-warm"]["justification"] = "not reproducible outside the matrix host"
    # 1 unknown of 2 classified items exceeds the 10% unknown budget
    assert not zoo.evaluate(out, THRESHOLDS, triage)["gates"]["failureClassification"]["pass"]


@POSIX
def test_unverified_cold_state_is_a_harness_error_that_stops_the_chain(tmp_path, fake_cli, monkeypatch):
    scenario = {"cacheListFails": True, "run": {"cuda": "pass", "auto": "pass"},
                "compile": {"cuda": "compiled"}, "auto": {"selected": "cuda"}}
    _, cells = run_matrix(tmp_path, fake_cli, scenario, ["cuda"], monkeypatch)
    assert cells["m/cuda/run-cold"]["status"] == "harness-error"
    assert "'cache list' failed" in cells["m/cuda/run-cold"]["verdict"]["reason"]
    for leg in ("compile-strict", "compile-partial", "run-warm"):
        assert cells[f"m/cuda/{leg}"]["status"] == "not-run"
        assert "harness error" in cells[f"m/cuda/{leg}"]["verdict"]["reason"]


def test_gate_rejects_plans_naming_unknown_providers(tmp_path):
    zoo.write_json_atomic(tmp_path / "plan.json", {"cells": ["m/tpu/run-cold"]})
    with pytest.raises(ValueError, match="tpu"):
        zoo.evaluate(tmp_path, THRESHOLDS, {})
    assert zoo.main(["gate", str(tmp_path)]) == 2


@POSIX
def test_cold_leg_uses_an_isolated_cache_root(tmp_path, fake_cli, monkeypatch):
    real_cache = tmp_path / "real-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(real_cache))
    (real_cache / "linml").mkdir(parents=True)
    (real_cache / "linml" / "cuda.fake").write_text("user artifact")
    scenario = {"run": {"cuda": "pass", "auto": "pass"}, "compile": {"cuda": "compiled"}, "auto": {"selected": "cuda"}}
    _, cells = run_matrix(tmp_path, fake_cli, scenario, ["cuda"], monkeypatch)
    assert cells["m/cuda/run-cold"]["cacheState"] == "cold"
    assert (real_cache / "linml" / "cuda.fake").read_text() == "user artifact"


# ------------------------------------------------------------------ review round 2


def test_matrix_anchors_relative_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = zoo.Matrix("./bin/linml", Path("results"), Path("store"), 1, True, False)
    assert m.out.is_absolute() and m.store.is_absolute()
    assert Path(m.linml).is_absolute()


def test_bare_cli_name_is_resolved_on_path_up_front(tmp_path, monkeypatch):
    fake = tmp_path / "bin" / "linml"
    monkeypatch.setattr(zoo.shutil, "which", lambda name: str(fake) if name == "linml" else None)
    assert Path(zoo.resolve_executable("linml")) == fake.resolve()


def test_missing_bare_cli_name_is_an_error_not_a_skip(monkeypatch):
    monkeypatch.setattr(zoo.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="cannot find 'linml'"):
        zoo.resolve_executable("linml")


def test_diverging_repetitions_make_the_cell_flaky(tmp_path, monkeypatch):
    def doc(provider):
        return json.dumps({"selectedProvider": "CUDAExecutionProvider", "fallbackChain": [],
                           "nodePlacements": [{"nodeName": "n", "provider": provider}]})
    outputs = iter([doc("CUDAExecutionProvider"), doc("CPUExecutionProvider")])
    monkeypatch.setattr(zoo, "run_cli", lambda *a, **k: _res(stdout=next(outputs)))
    m = zoo.Matrix(str(tmp_path / "linml"), tmp_path, tmp_path, repetitions=2, rehearsal=True, keep_profiles=False)
    status, verdict, runs = m.repeated_run(["run"], {}, 5, tmp_path)
    assert status == "flaky" and len(runs) == 2
    assert len(verdict["repetitionVerdicts"]) == 2


def test_measured_results_are_gated_only_with_their_frozen_thresholds(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    snapshot = out / "thresholds.json"
    snapshot.write_text(zoo.THRESHOLDS_PATH.read_text())
    frozen = zoo.sha256_file(snapshot)
    zoo.write_json_atomic(out / "env.json", {"rehearsal": False, "freeze": {"hashes": {"thresholds.json": frozen}}})
    assert zoo.thresholds_for(out)["gates"]
    snapshot.write_text(snapshot.read_text().replace('"maxUnknownFraction": 0.1', '"maxUnknownFraction": 1.0'))
    with pytest.raises(ValueError, match="frozen thresholds"):
        zoo.thresholds_for(out)
    zoo.write_json_atomic(out / "env.json", {"rehearsal": True})
    assert zoo.thresholds_for(out)["gates"]  # rehearsal re-gating stays unrestricted


def test_results_without_env_json_are_refused(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="env.json is missing"):
        zoo.thresholds_for(out)
    zoo.write_json_atomic(out / "env.json", {"rehearsal": "yes"})
    with pytest.raises(ValueError, match="boolean 'rehearsal'"):
        zoo.thresholds_for(out)


def test_selected_provider_with_only_other_provider_kernels_is_nominal():
    # Selected TensorRT, but every profiled kernel ran on CUDA: TensorRT ran nothing.
    cell = {"verdict": {"placements": {"CUDAExecutionProvider": 340}, "placementObservable": True}}
    assert zoo.nominal_only(cell, "TensorrtExecutionProvider") is True
    assert zoo.nominal_only(cell, "CUDAExecutionProvider") is False
    assert zoo.nominal_only({"verdict": {"placements": {}}}, "TensorrtExecutionProvider") is False


@POSIX
def test_missing_placement_evidence_never_passes(tmp_path, fake_cli, monkeypatch):
    no_placements = {"status": "pass", "placements": {}}
    scenario = {"run": {"cuda": {"cold": no_placements}, "auto": {"cold": no_placements}},
                "compile": {"cuda": "unsupported"}, "auto": {"selected": "cuda"}}
    out, _ = run_matrix(tmp_path, fake_cli, scenario, ["cuda"], monkeypatch)
    g = zoo.evaluate(out, THRESHOLDS, {})["gates"]
    assert [v["id"] for v in g["noSilentDegradation"]["violations"]] == ["gate:noSilentDegradation:m/cuda/run-cold"]
    assert "no profiled kernel placements" in g["selectionCorrectness"]["violations"][0]["detail"]
