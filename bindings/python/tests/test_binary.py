import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from linml.binary import find_linml_binary, get_dotnet_env, get_linml_binary

class TestBinary(unittest.TestCase):
    def test_find_linml_binary(self):
        cmd = find_linml_binary()
        self.assertIsNotNone(cmd)
        self.assertIsInstance(cmd, list)
        self.assertGreater(len(cmd), 0)

    def test_get_linml_binary(self):
        cmd = get_linml_binary()
        self.assertIsInstance(cmd, list)
        self.assertGreater(len(cmd), 0)

    def test_env_override(self):
        with tempfile.NamedTemporaryFile() as tmp:
            old_val = os.environ.get("LINML_BIN")
            try:
                os.environ["LINML_BIN"] = tmp.name
                cmd = find_linml_binary()
                self.assertIsNotNone(cmd)
                self.assertEqual(cmd, [tmp.name])
            finally:
                if old_val is not None:
                    os.environ["LINML_BIN"] = old_val
                else:
                    os.environ.pop("LINML_BIN", None)

    def test_env_override_nonexistent_raises_value_error(self):
        old_val = os.environ.get("LINML_BIN")
        try:
            os.environ["LINML_BIN"] = "/nonexistent/fake_linml_path"
            with self.assertRaises(ValueError):
                find_linml_binary()
        finally:
            if old_val is not None:
                os.environ["LINML_BIN"] = old_val
            else:
                os.environ.pop("LINML_BIN", None)

    def test_python_wrapper_excluded_from_path(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_cli = Path(tmpdir) / "linml"
            with open(fake_cli, "w") as f:
                f.write("#!/usr/bin/env python3\nimport sys\n")
            os.chmod(fake_cli, 0o755)

            old_bin = os.environ.pop("LINML_BIN", None)
            old_path = os.environ.get("PATH", "")
            try:
                os.environ["PATH"] = f"{tmpdir}{os.pathsep}{old_path}"
                cmd = find_linml_binary()
                if cmd:
                    self.assertNotEqual(cmd, [str(fake_cli)])
            finally:
                os.environ["PATH"] = old_path
                if old_bin:
                    os.environ["LINML_BIN"] = old_bin


class TestDotnetEnv(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dotnet = Path(tmp.name) / ".dotnet"
        self.dotnet.mkdir()
        # clear=True keeps the real environment (and any secrets in it) out of
        # assertion messages and test logs.
        patched = mock.patch.dict(os.environ, {"HOME": tmp.name, "PATH": "/usr/bin"}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)

    def _add_host(self):
        host = self.dotnet / "dotnet"
        host.write_text("")
        host.chmod(0o755)

    def _add_runtime(self, version):
        (self.dotnet / "shared" / "Microsoft.NETCore.App" / version).mkdir(parents=True)

    def assert_not_overridden(self):
        env = get_dotnet_env()
        self.assertIsNone(env.get("DOTNET_ROOT"))
        self.assertEqual(env["PATH"], "/usr/bin")

    def test_sentinel_only_dotnet_dir_is_ignored(self):
        (self.dotnet / "10.0.405.dotnetFirstUseSentinel").write_text("")
        self.assert_not_overridden()

    def test_dotnet_dir_without_runtime_is_ignored(self):
        self._add_host()
        self.assert_not_overridden()

    def test_runtime_without_host_is_ignored(self):
        self._add_runtime("10.0.5")
        self.assert_not_overridden()

    def test_runtime_of_another_major_version_is_ignored(self):
        self._add_host()
        self._add_runtime("8.0.11")
        self.assert_not_overridden()

    def test_usable_runtime_is_used(self):
        self._add_host()
        self._add_runtime("10.0.5")
        env = get_dotnet_env()
        self.assertEqual(env["DOTNET_ROOT"], str(self.dotnet))
        self.assertEqual(env["PATH"], f"{self.dotnet}{os.pathsep}/usr/bin")

    def test_existing_dotnet_root_is_kept(self):
        self._add_host()
        self._add_runtime("10.0.5")
        os.environ["DOTNET_ROOT"] = "/opt/dotnet"
        env = get_dotnet_env()
        self.assertEqual(env["DOTNET_ROOT"], "/opt/dotnet")
        self.assertEqual(env["PATH"], f"{self.dotnet}{os.pathsep}/usr/bin")


if __name__ == "__main__":
    unittest.main()
