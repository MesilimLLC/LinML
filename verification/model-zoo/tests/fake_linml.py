#!/usr/bin/env python3
"""Scriptable stand-in for the linml CLI, driven by $FAKE_LINML_SCENARIO (a JSON file).

Scenario keys:
  run:      {provider|"auto": {"cold": BEHAVIOR, "warm": BEHAVIOR}}   (BEHAVIOR may be a bare string)
  compile:  {provider: "compiled" | "passthrough" | "unsupported" | "fail" | "crash" | "hang"}
  auto:     {"selected": provider, "fallbackChain": [[provider, reason], ...]}

A run BEHAVIOR is "pass" | "skip" | "fail" | "crash" | "hang" or
{"status": "pass", "placements": {"cuda": 3, "cpu": 1}}.
Artifacts are fake files under $XDG_CACHE_HOME/linml, so `cache list/clear` work.
"""

import json
import os
import signal
import sys
import time
from pathlib import Path

EP = {
    "cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider", "trt": "TensorrtExecutionProvider",
    "trt-rtx": "NvTensorRTRTXExecutionProvider", "openvino": "OpenVINOExecutionProvider",
    "qnn": "QNNExecutionProvider", "migraphx": "MIGraphXExecutionProvider",
}


def arg(args, name, default=None):
    return args[args.index(name) + 1] if name in args else default


def cache_dir():
    return Path(os.environ["XDG_CACHE_HOME"]) / "linml"


def artifacts(provider=None):
    d = cache_dir()
    if not d.exists():
        return []
    return sorted(p for p in d.glob("*.fake") if provider is None or p.stem == provider)


def act(behavior):
    if behavior == "crash":
        os.kill(os.getpid(), signal.SIGSEGV)
    if behavior == "hang":
        time.sleep(3600)


def fail(message, code):
    print(f"Error: {message}", file=sys.stderr)
    return code


def cmd_version(args, scenario):
    print("0.0.0-fake")
    return 0


def cmd_inspect(args, scenario):
    print(json.dumps({"inputs": [{"name": "x", "dataType": "float32", "shape": [-1, 2],
                                  "symbolicDimensions": ["batch", ""]}],
                      "opsetImports": [{"domain": "", "version": 17}], "graph": {"nodeCount": 2}}))
    return 0


def cmd_cache(args, scenario):
    sub = args[1] if len(args) > 1 else None
    if sub == "clear":
        for p in artifacts():
            p.unlink()
        print(json.dumps({"deleted": 0}))
        return 0
    if sub != "list":
        return fail(f"unsupported cache subcommand {sub!r}", 2)
    if scenario.get("cacheListFails"):
        return fail("cache root unreadable", 1)
    print(json.dumps({"count": len(artifacts()), "entries": [{"provider": p.stem} for p in artifacts()]}))
    return 0


def compile_behavior(args, scenario, provider):
    behavior = scenario.get("compile", {}).get(provider, "unsupported")
    partial_ok = "--allow-partial" in args and scenario.get("partial", {}).get(provider) == "compiled"
    return "compiled" if behavior == "fail" and partial_ok else behavior


def cmd_compile(args, scenario):
    provider = arg(args, "--provider")
    act(scenario.get("compile", {}).get(provider, "unsupported"))
    behavior = compile_behavior(args, scenario, provider)
    row = {"provider": EP[provider], "success": behavior in ("compiled", "passthrough"),
           "unsupported": behavior in ("passthrough", "unsupported"), "detail": behavior,
           "durationMs": 1, "artifactBytes": 10}
    if row["success"]:
        cache_dir().mkdir(parents=True, exist_ok=True)
        (cache_dir() / f"{provider}.fake").write_text("artifact")
    print(json.dumps([row]))
    return 0


def run_behavior(scenario, provider):
    state = "warm" if provider and artifacts(provider) else "cold"
    spec = scenario.get("run", {}).get(provider or "auto", {})
    behavior = spec.get(state, spec.get("cold", "pass")) if isinstance(spec, dict) else spec
    return {"status": behavior} if isinstance(behavior, str) else behavior


def inference_result(scenario, provider, behavior):
    auto = scenario.get("auto", {})
    if provider:
        selected, chain = behavior.get("selectAs", provider), []
    else:
        selected = auto.get("selected", "cpu")
        chain = [{"provider": EP[p], "reason": r} for p, r in auto.get("fallbackChain", [])]
    placements = behavior.get("placements", {selected: 2})
    return {
        "requestedProvider": EP[provider] if provider else None,
        "selectedProvider": EP[selected],
        "fallbackOccurred": False,
        "fallbackChain": chain,
        "outputs": [{"name": "y", "dataType": "Float32", "shape": [1, 2], "data": [1.0, 2.0]}],
        "model": {"sha256": "x"},
        "runtimeVersion": "fake",
        "nodePlacements": [{"nodeName": f"n{i}", "provider": EP[p]} for p, n in placements.items() for i in range(n)],
    }


def cmd_run(args, scenario):
    provider = arg(args, "--provider")
    behavior = run_behavior(scenario, provider)
    act(behavior["status"])
    if behavior["status"] == "skip":
        return fail(f"Provider {provider} is not available on this host.", 3)
    if behavior["status"] == "fail":
        return fail("kernel launch failed", 1)
    print(json.dumps(inference_result(scenario, provider, behavior), indent=2))
    return 0


COMMANDS = {"--version": cmd_version, "inspect": cmd_inspect, "cache": cmd_cache,
            "compile": cmd_compile, "run": cmd_run}


def main():
    args = sys.argv[1:]
    scenario = json.loads(Path(os.environ["FAKE_LINML_SCENARIO"]).read_text())
    if not args:
        return fail("no command given", 2)
    handler = COMMANDS.get(args[0])
    return handler(args, scenario) if handler else fail(f"unknown command {args[0]}", 2)


if __name__ == "__main__":
    sys.exit(main())
