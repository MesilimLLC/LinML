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


def main():
    args = sys.argv[1:]
    scenario = json.loads(Path(os.environ["FAKE_LINML_SCENARIO"]).read_text())
    if not args:
        print("Error: no command given", file=sys.stderr)
        return 2
    cmd = args[0]

    if cmd == "--version":
        print("0.0.0-fake")
        return 0
    if cmd == "inspect":
        print(json.dumps({"inputs": [{"name": "x", "dataType": "float32", "shape": [-1, 2],
                                      "symbolicDimensions": ["batch", ""]}],
                          "opsetImports": [{"domain": "", "version": 17}], "graph": {"nodeCount": 2}}))
        return 0
    if cmd == "cache":
        sub = args[1] if len(args) > 1 else None
        if sub == "clear":
            for p in artifacts():
                p.unlink()
            print(json.dumps({"deleted": 0}))
            return 0
        if sub == "list":
            if scenario.get("cacheListFails"):
                print("Error: cache root unreadable", file=sys.stderr)
                return 1
            print(json.dumps({"count": len(artifacts()), "entries": [{"provider": p.stem} for p in artifacts()]}))
            return 0
        print(f"Error: unsupported cache subcommand {sub!r}", file=sys.stderr)
        return 2
    if cmd == "compile":
        provider = arg(args, "--provider")
        behavior = scenario.get("compile", {}).get(provider, "unsupported")
        act(behavior)
        if behavior == "fail" and "--allow-partial" in args and scenario.get("partial", {}).get(provider) == "compiled":
            behavior = "compiled"
        row = {"provider": EP[provider], "success": behavior in ("compiled", "passthrough"),
               "unsupported": behavior in ("passthrough", "unsupported"), "detail": behavior,
               "durationMs": 1, "artifactBytes": 10}
        if row["success"]:
            cache_dir().mkdir(parents=True, exist_ok=True)
            (cache_dir() / f"{provider}.fake").write_text("artifact")
        print(json.dumps([row]))
        return 0
    if cmd == "run":
        provider = arg(args, "--provider")
        key = provider or "auto"
        state = "warm" if provider and artifacts(provider) else "cold"
        spec = scenario.get("run", {}).get(key, {})
        behavior = spec.get(state, spec.get("cold", "pass")) if isinstance(spec, dict) else spec
        if isinstance(behavior, str):
            behavior = {"status": behavior}
        act(behavior["status"])
        if behavior["status"] == "skip":
            print(f"Error: Provider {provider} is not available on this host.", file=sys.stderr)
            return 3
        if behavior["status"] == "fail":
            print("Error: kernel launch failed", file=sys.stderr)
            return 1
        auto = scenario.get("auto", {})
        selected = provider or auto.get("selected", "cpu")
        chain = [] if provider else [{"provider": EP[p], "reason": r} for p, r in auto.get("fallbackChain", [])]
        if provider and behavior.get("selectAs"):
            selected = behavior["selectAs"]
        placements = behavior.get("placements", {selected: 2})
        nodes = [{"nodeName": f"n{i}", "provider": EP[p]} for p, n in placements.items() for i in range(n)]
        print(json.dumps({
            "requestedProvider": EP[provider] if provider else None,
            "selectedProvider": EP[selected],
            "fallbackOccurred": False,
            "fallbackChain": chain,
            "outputs": [{"name": "y", "dataType": "Float32", "shape": [1, 2], "data": [1.0, 2.0]}],
            "model": {"sha256": "x"},
            "runtimeVersion": "fake",
            "nodePlacements": nodes,
        }, indent=2))
        return 0
    print(f"Error: unknown command {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
