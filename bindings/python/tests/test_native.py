"""Tests for the in-process native backend (liblinml via ctypes).

Skipped when liblinml.so is not available (e.g. platforms without the native
build). Set LINML_NATIVE_LIB to point at a specific build; the development
checkout default (artifacts/native/linux-x64/liblinml.so) is also picked up.
"""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import linml
from linml import _native
from linml._native import NativeLibraryError

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
TINY_MODEL = REPO_ROOT / "tests" / "fixtures" / "model.onnx"

def _native_available() -> bool:
    try:
        _native.load_library()
        return True
    except NativeLibraryError:
        # Skip only when native support is genuinely absent. A configured or
        # existing library that cannot load means the build is broken.
        if os.environ.get("LINML_NATIVE_LIB") or any(
            c.is_file() for c in _native._library_candidates()
        ):
            raise
        return False


NATIVE_AVAILABLE = _native_available()


@unittest.skipUnless(NATIVE_AVAILABLE, "liblinml is not available on this machine")
class TestNativeBackend(unittest.TestCase):
    def test_native_backend_inference_matches_cli_fixture(self):
        with linml.InferenceSession(TINY_MODEL, provider="cpu", backend="native") as session:
            self.assertEqual(session.backend, "native")
            result = session.predict({"x": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]})
            self.assertEqual(result.selected_provider, "CPUExecutionProvider")
            self.assertEqual(
                list(result.outputs["y"].data),
                [11.0, 22.0, 13.0, 24.0, 15.0, 26.0],
            )

    def test_auto_backend_prefers_native_when_available(self):
        with linml.InferenceSession(TINY_MODEL, provider="cpu", backend="auto") as session:
            self.assertEqual(session.backend, "native")

    def test_health_reports_native_service(self):
        with linml.InferenceSession(TINY_MODEL, provider="cpu", backend="native") as session:
            session.predict({"x": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]})
            health = session.health()
            self.assertEqual(health.service, "linml-native")
            self.assertEqual(health.status, "healthy")
            self.assertEqual(health.selected_provider, "CPUExecutionProvider")

    def test_invalid_provider_raises_with_message(self):
        with self.assertRaises(RuntimeError) as ctx:
            linml.InferenceSession(TINY_MODEL, provider="not-a-provider", backend="native")
        self.assertIn("not-a-provider", str(ctx.exception))

    def test_missing_model_raises(self):
        with self.assertRaises(FileNotFoundError):
            linml.InferenceSession("/nonexistent/model.onnx", backend="native")

    def test_malformed_tensor_payload_surfaces_native_error(self):
        with linml.InferenceSession(TINY_MODEL, provider="cpu", backend="native") as session:
            with self.assertRaises(Exception):
                session.predict([{"name": "x", "type": "float32", "shape": [3, 2], "data": "not-a-list"}])

    def test_native_library_reports_version(self):
        lib = _native.load_library()
        ptr = lib.linml_version()
        import ctypes

        self.assertTrue(ctypes.string_at(ptr).decode().startswith("linml/"))


class TestBackendSelection(unittest.TestCase):
    """Backend choice, checked without the native library or a real daemon."""

    def test_auto_backend_falls_back_to_daemon_when_native_unavailable(self):
        with patch.object(
            _native.NativeSession, "__init__", side_effect=NativeLibraryError("nope")
        ), patch.object(linml.InferenceSession, "_start_server") as start:
            with linml.InferenceSession(TINY_MODEL, backend="auto") as session:
                self.assertEqual(session.backend, "daemon")
            start.assert_called_once_with()

    def test_request_timeout_selects_daemon(self):
        with patch.object(_native.NativeSession, "__init__") as native, patch.object(
            linml.InferenceSession, "_start_server"
        ) as start:
            with linml.InferenceSession(TINY_MODEL, request_timeout=0.1) as session:
                self.assertEqual(session.backend, "daemon")
                self.assertEqual(session.request_timeout, 0.1)
            native.assert_not_called()
            start.assert_called_once_with()

    def test_native_backend_rejects_request_timeout(self):
        with self.assertRaises(ValueError):
            linml.InferenceSession(TINY_MODEL, backend="native", request_timeout=0.1)


if __name__ == "__main__":
    unittest.main()
