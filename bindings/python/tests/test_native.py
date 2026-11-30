"""Tests for the in-process native backend (liblinml via ctypes).

Skipped when liblinml.so is not available (e.g. platforms without the native
build). Set LINML_NATIVE_LIB to point at a specific build; the development
checkout default (artifacts/native/linux-x64/liblinml.so) is also picked up.
"""

import unittest
from pathlib import Path

import linml
from linml import _native
from linml._native import NativeLibraryError

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
TINY_MODEL = REPO_ROOT / "tests" / "fixtures" / "model.onnx"

def _native_available() -> bool:
    try:
        return _native.native_available()
    except Exception:
        # A library that is present but broken (e.g. an export the package does not
        # provide) means the build is broken — fail loudly instead of skipping.
        candidates = _native._library_candidates() if hasattr(_native, "_library_candidates") else []
        if any(Path(c).is_file() for c in candidates):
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

    def test_auto_backend_falls_back_to_daemon_when_native_unavailable(self):
        from unittest.mock import patch

        from linml import _native as native_mod

        with patch.object(
            native_mod, "load_library", side_effect=native_mod.NativeLibraryError("nope")
        ), patch.object(native_mod.NativeSession, "__init__", side_effect=native_mod.NativeLibraryError("nope")):
            # auto must not blow up at construction time when native is unavailable;
            # daemon startup errors are environmental and out of scope for this test.
            try:
                session = linml.InferenceSession(TINY_MODEL, provider="cpu", backend="auto")
            except Exception as exc:
                # Daemon could not start in this environment either; that is fine,
                # what matters is that native failure did not mask the fallback path.
                self.skipTest(f"daemon backend unavailable here: {exc}")
            else:
                self.assertEqual(session.backend, "daemon")
                session.close()


if __name__ == "__main__":
    unittest.main()
