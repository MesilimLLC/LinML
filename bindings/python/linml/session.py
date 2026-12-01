from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .binary import get_dotnet_env, get_linml_binary
from .client import InferenceClient
from .models import HealthResponse, InferenceResult, TensorOutput, TensorSpec


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class InferenceSession:
    """Manages an active ONNX Runtime session.

    By default (``backend="auto"``) the session runs in-process through liblinml
    (the native C ABI over the same pipeline as `linml run`) when the library is
    available, and otherwise falls back to embedding an `linml serve` daemon.
    Pass ``backend="native"`` to require the in-process backend (an error is raised
    if liblinml is unavailable), or ``backend="daemon"`` to always use the daemon.

    Setting ``request_timeout`` needs the daemon, because an in-process call cannot
    be interrupted: ``auto`` then uses the daemon, and ``native`` rejects it.
    Unset, daemon requests time out after 30 seconds and native calls are unbounded.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        provider: Optional[str] = None,
        require_provider: bool = False,
        ep_options: Optional[Dict[str, str]] = None,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        startup_timeout: float = 120.0,
        request_timeout: Optional[float] = None,
        backend: str = "auto",
    ):
        self.model_path = str(Path(model_path).resolve())
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.provider = provider
        self.require_provider = require_provider
        self.ep_options = ep_options or {}
        self.host = host
        self._user_port = port
        self.port = port
        self.startup_timeout = startup_timeout
        self.request_timeout = 30.0 if request_timeout is None else request_timeout

        if backend not in ("auto", "native", "daemon"):
            raise ValueError(f"backend must be 'auto', 'native' or 'daemon', not {backend!r}")
        if request_timeout is not None:
            if backend == "native":
                raise ValueError(
                    "request_timeout is not supported by backend='native'; use 'daemon' or 'auto'"
                )
            backend = "daemon"
        self.backend = backend
        self._native = None
        self._last_provider: Optional[str] = None
        self._last_fallback: List[Any] = []

        self.endpoint = ""
        self._process: Optional[subprocess.Popen] = None
        self._client: Optional[InferenceClient] = None
        self._server_verified = False
        self._closed = False

        if backend in ("auto", "native"):
            from ._native import NativeLibraryError, NativeSession

            try:
                self._native = NativeSession(
                    self.model_path, provider, dict(self.ep_options), require_provider
                )
                self.backend = "native"
                self.endpoint = "native://in-process"
            except NativeLibraryError as exc:
                if backend == "native":
                    raise RuntimeError(
                        f"backend='native' requested but liblinml could not be loaded: {exc}"
                    ) from exc
                # auto: fall through to the daemon backend
            # A loadable library whose session creation fails is a real error
            # (bad model, unmet provider requirement); do not mask it by falling back.

        if self._native is None:
            self.backend = "daemon"
            self._start_server()

    def _start_server(self):
        max_attempts = 3 if self._user_port is None else 1
        last_err: Optional[Exception] = None

        for attempt in range(max_attempts):
            self.port = self._user_port or _get_free_port()
            formatted_host = f"[{self.host}]" if ":" in self.host and not self.host.startswith("[") else self.host
            self.endpoint = f"http://{formatted_host}:{self.port}"

            base_cmd = get_linml_binary()
            cmd = base_cmd + [
                "serve",
                "--model", self.model_path,
                "--host", self.host,
                "--port", str(self.port),
            ]

            if self.provider:
                cmd.extend(["--provider", self.provider])
            if self.require_provider:
                cmd.append("--require-provider")
            for k, v in self.ep_options.items():
                cmd.extend(["--ep-option", f"{k}={v}"])

            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                env=get_dotnet_env(),
            )

            self._client = InferenceClient(endpoint=self.endpoint, timeout=self.request_timeout)
            health_client = InferenceClient(endpoint=self.endpoint, timeout=1.0)

            # Wait for daemon readiness
            deadline = time.time() + self.startup_timeout
            started = False

            while time.time() < deadline:
                # Check if process crashed early
                if self._process.poll() is not None:
                    stderr_output = ""
                    if self._process.stderr:
                        try:
                            stderr_output = self._process.stderr.read()
                        except Exception:
                            stderr_output = "(stderr unavailable)"
                    last_err = RuntimeError(
                        f"LinML serve process exited prematurely with code {self._process.returncode}: {stderr_output}"
                    )
                    break

                try:
                    health = health_client.health()
                    if health.status.lower() in ("healthy", "ready"):
                        # Verify process identity
                        if health.process_id is not None and health.process_id != self._process.pid:
                            # Port claimed by unrelated server
                            time.sleep(0.05)
                            continue

                        # Verify model identity
                        model_info = health.model
                        if model_info and isinstance(model_info, dict):
                            reported_path = model_info.get("path")
                            if reported_path:
                                try:
                                    if Path(reported_path).resolve() != Path(self.model_path).resolve():
                                        time.sleep(0.05)
                                        continue
                                except Exception:
                                    pass

                        self._server_verified = True
                        started = True
                        break
                except Exception as e:
                    last_err = e
                    time.sleep(0.05)

            if started:
                return

            # Cleanup this attempt before next attempt
            if self._process:
                try:
                    self._process.terminate()
                    self._process.wait(timeout=1.0)
                except Exception:
                    try:
                        self._process.kill()
                    except Exception:
                        pass
                self._process = None

        self.close()
        raise TimeoutError(
            f"Timed out waiting for LinML server to start on {self.endpoint}: {last_err}"
        )

    def predict(
        self,
        inputs: Optional[Union[Dict[str, Any], List[Union[TensorSpec, Dict[str, Any]]]]] = None,
        **kwargs: Any,
    ) -> InferenceResult:
        """Run model inference on the active session."""
        if self._closed:
            raise RuntimeError("InferenceSession is closed.")
        if self._native is not None:
            result = self._native.predict(inputs, **kwargs)
            self._last_provider = result.selected_provider
            self._last_fallback = result.fallback_chain
            return result
        if self._client is None:
            raise RuntimeError("InferenceSession is not connected.")
        return self._client.predict(inputs=inputs, **kwargs)

    def run(
        self,
        output_names: Optional[List[str]] = None,
        input_feed: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        """ONNX Runtime-compatible API: session.run([output_names], input_feed).

        Returns list of NumPy arrays (or list data if NumPy is not installed) in order of output_names.
        """
        if input_feed is None:
            raise ValueError("input_feed dictionary must be provided.")

        result = self.predict(input_feed)

        if output_names:
            ordered_outputs: List[Any] = []
            for name in output_names:
                if name not in result.outputs:
                    raise KeyError(f"Requested output '{name}' not found in model outputs: {list(result.outputs.keys())}")
                tensor_out = result.outputs[name]
                try:
                    ordered_outputs.append(tensor_out.to_numpy())
                except RuntimeError:
                    ordered_outputs.append(tensor_out.data)
            return ordered_outputs

        # Default: return all outputs in dict order
        out_list: List[Any] = []
        for tensor_out in result.outputs.values():
            try:
                out_list.append(tensor_out.to_numpy())
            except RuntimeError:
                out_list.append(tensor_out.data)
        return out_list

    def health(self):
        """Query server health and selected provider status."""
        if self._closed:
            raise RuntimeError("InferenceSession is closed.")
        if self._native is not None:
            selected = self._last_provider or getattr(self._native, "selected_provider", None) or self.provider or "auto"
            return HealthResponse(
                status="healthy",
                service="linml-native",
                selected_provider=selected,
                fallback_chain=self._last_fallback,
                model={"path": self.model_path},
            )
        if self._client is None:
            raise RuntimeError("InferenceSession is not connected.")
        return self._client.health()

    def close(self):
        """Shut down the background server and cleanup resources."""
        if self._closed:
            return
        self._closed = True

        if self._native is not None:
            try:
                self._native.close()
            finally:
                self._native = None
            return

        if self._client:
            if self._server_verified and self._process and self._process.poll() is None:
                try:
                    self._client.shutdown()
                except Exception:
                    pass
            self._client = None

        if self._process:
            if self._process.stdout:
                try:
                    self._process.stdout.close()
                except Exception:
                    pass
            if self._process.stderr:
                try:
                    self._process.stderr.close()
                except Exception:
                    pass
            try:
                self._process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self._process.kill()
            self._process = None

    def __enter__(self) -> "InferenceSession":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
