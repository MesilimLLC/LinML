"""In-process access to liblinml (C ABI over the LinML session pipeline).

This module is an implementation detail of the package. It is only usable on
platforms where liblinml is available (Linux x86_64 today); everywhere else it
raises NativeLibraryError and the public API falls back to the daemon backend.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from ._payload import build_tensor_specs
from .models import InferenceResult


class NativeLibraryError(RuntimeError):
    """liblinml could not be found or loaded on this platform."""


class NativeSessionError(RuntimeError):
    """The native library reported an error (bad input, inference failure, ...)."""


def _library_candidates() -> List[Path]:
    env = os.environ.get("LINML_NATIVE_LIB")
    if env:
        return [Path(env)]

    candidates: List[Path] = []
    # 1. Bundled inside the wheel (platform wheels only).
    candidates.append(Path(__file__).resolve().parent / "_native" / "liblinml.so")
    # 2. Development checkout convenience: artifacts/native/<rid>/liblinml.so.
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / "artifacts" / "native" / "linux-x64" / "liblinml.so")
    # 3. System-wide install location used by install scripts.
    candidates.append(Path.home() / ".local" / "share" / "linml" / "liblinml.so")
    candidates.append(Path("/usr/lib/linml/liblinml.so"))
    return candidates


def _configure(lib: ctypes.CDLL) -> None:
    lib.linml_version.restype = ctypes.c_void_p
    lib.linml_last_error.restype = ctypes.c_void_p
    lib.linml_session_create.restype = ctypes.c_void_p
    lib.linml_session_create.argtypes = [
        ctypes.c_char_p,  # model_path
        ctypes.c_char_p,  # provider (nullable)
        ctypes.c_char_p,  # ep_options_json (nullable)
        ctypes.c_int,     # require_provider
    ]
    lib.linml_session_run.restype = ctypes.c_void_p
    lib.linml_session_run.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.linml_session_provider.restype = ctypes.c_void_p
    lib.linml_session_provider.argtypes = [ctypes.c_void_p]
    lib.linml_session_free.argtypes = [ctypes.c_void_p]
    lib.linml_string_free.argtypes = [ctypes.c_void_p]


_loaded: Optional[ctypes.CDLL] = None
_load_error: Optional[str] = None


def load_library() -> ctypes.CDLL:
    """Load (once) and return the liblinml handle, or raise NativeLibraryError."""
    global _loaded, _load_error
    if _loaded is not None:
        return _loaded
    attempts: List[str] = []
    for candidate in _library_candidates():
        if not candidate.is_file():
            attempts.append(f"{candidate}: not found")
            continue
        try:
            lib = ctypes.CDLL(str(candidate))
        except OSError as exc:
            attempts.append(f"{candidate}: {exc}")
            continue
        _configure(lib)
        _loaded = lib
        _load_error = None
        return lib
    _load_error = "; ".join(attempts) or "no candidate paths"
    raise NativeLibraryError(
        "liblinml is not available on this system. Install a platform wheel of linml "
        "(e.g. pip install linml), or set LINML_NATIVE_LIB to the full path of liblinml.so. "
        f"Tried: {_load_error}"
    )


def native_available() -> bool:
    try:
        load_library()
        return True
    except NativeLibraryError:
        return False


def _last_error(lib: ctypes.CDLL) -> str:
    ptr = lib.linml_last_error()
    if not ptr:
        return "unknown error"
    try:
        return ctypes.string_at(ptr).decode("utf-8", errors="replace")
    except Exception:
        return "unknown error"


class NativeSession:
    """Thin wrapper over a linml_session_* handle. Not thread-safe for concurrent runs."""

    def __init__(
        self,
        model_path: str,
        provider: Optional[str] = None,
        ep_options: Optional[Dict[str, str]] = None,
        require_provider: bool = False,
    ) -> None:
        lib = load_library()
        options_json = json.dumps(ep_options).encode("utf-8") if ep_options else None
        handle = lib.linml_session_create(
            model_path.encode("utf-8"),
            provider.encode("utf-8") if provider else None,
            options_json,
            1 if require_provider else 0,
        )
        if not handle:
            raise NativeSessionError(f"failed to create session: {_last_error(lib)}")
        self._lib = lib
        self._handle: Optional[int] = handle
        self.model_path = model_path
        provider_ptr = lib.linml_session_provider(ctypes.c_void_p(handle))
        try:
            selected = ctypes.string_at(provider_ptr).decode("utf-8") if provider_ptr else "unknown"
        finally:
            if provider_ptr:
                lib.linml_string_free(ctypes.c_void_p(provider_ptr))
        self.selected_provider = selected

    @property
    def version(self) -> str:
        ptr = self._lib.linml_version()
        return ctypes.string_at(ptr).decode("utf-8") if ptr else "unknown"

    def run(
        self,
        inputs: Optional[Dict[str, Any]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run inference; returns the raw result dict (same schema as the daemon's /predict response)."""
        if self._handle is None:
            raise NativeSessionError("session is closed")
        specs = build_tensor_specs(inputs, kwargs or {})
        payload = json.dumps({"tensors": specs}).encode("utf-8")
        ptr = self._lib.linml_session_run(ctypes.c_void_p(self._handle), payload)
        if not ptr:
            raise NativeSessionError(f"inference failed: {_last_error(self._lib)}")
        try:
            raw = ctypes.string_at(ptr).decode("utf-8")
        finally:
            self._lib.linml_string_free(ctypes.c_void_p(ptr))
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise NativeSessionError(f"native runtime returned invalid JSON: {exc}") from exc

    def predict(
        self,
        inputs: Optional[Any] = None,
        **kwargs: Any,
    ) -> InferenceResult:
        return InferenceResult.from_dict(self.run(inputs, kwargs))

    def close(self) -> None:
        if self._handle is not None:
            self._lib.linml_session_free(ctypes.c_void_p(self._handle))
            self._handle = None

    def __enter__(self) -> "NativeSession":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
