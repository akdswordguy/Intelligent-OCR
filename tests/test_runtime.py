"""The thread settings that keep the frozen app from corrupting its heap.

The bug these guard against was invisible from source and silent when frozen -
the window simply vanished - so every part of the arrangement is checked here:
the values, that they are set before torch is imported, that torch itself is
pinned, and that only one OpenMP runtime ships in a built bundle.
"""

from __future__ import annotations

import ast
import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_qt.runtime import THREAD_ENV, configure_threads  # noqa: E402

SPEC = PROJECT_ROOT / "packaging" / "intelligent_ocr.spec"
HOOK = PROJECT_ROOT / "packaging" / "rthook_threads.py"


class ConfigureThreadsTests(unittest.TestCase):
    def test_it_pins_openmp_to_one_thread(self):
        env: dict[str, str] = {}
        applied = configure_threads(env)
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        self.assertEqual(env["KMP_DUPLICATE_LIB_OK"], "TRUE")
        self.assertEqual(applied, env)

    def test_a_value_the_person_set_is_left_alone(self):
        # So a run can be told to use four threads for a measurement without
        # editing code - which is how the fix itself was tested.
        env = {"OMP_NUM_THREADS": "4"}
        applied = configure_threads(env)
        self.assertEqual(env["OMP_NUM_THREADS"], "4")
        self.assertNotIn("OMP_NUM_THREADS", applied)
        self.assertIn("KMP_DUPLICATE_LIB_OK", applied)

    def test_an_empty_value_counts_as_unset(self):
        env = {"OMP_NUM_THREADS": ""}
        configure_threads(env)
        self.assertEqual(env["OMP_NUM_THREADS"], "1")

    def test_it_defaults_to_the_real_environment(self):
        keep = {name: os.environ.get(name) for name in THREAD_ENV}
        try:
            for name in THREAD_ENV:
                os.environ.pop(name, None)
            configure_threads()
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "1")
        finally:
            for name, value in keep.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


class TorchThreadTests(unittest.TestCase):
    def test_torch_is_pinned_to_one_intra_op_thread(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch is not installed in this environment")
        from src.app_qt.runtime import limit_torch_threads

        self.assertEqual(limit_torch_threads(), 1)


class RuntimeHookTests(unittest.TestCase):
    """The hook is the only thing that runs before the first import."""

    def test_the_spec_installs_the_hook(self):
        text = SPEC.read_text(encoding="utf-8")
        tree = ast.parse(text)
        hooks = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Analysis":
                for keyword in node.keywords:
                    if keyword.arg == "runtime_hooks":
                        hooks = ast.unparse(keyword.value)
        self.assertIsNotNone(hooks, "Analysis has no runtime_hooks argument")
        self.assertIn("rthook_threads", hooks)

    def test_the_hook_exists_and_configures_the_threads(self):
        self.assertTrue(HOOK.exists(), f"{HOOK} is missing")
        text = HOOK.read_text(encoding="utf-8")
        self.assertIn("configure_threads()", text)
        # It must not drag in anything heavy: whatever it imports is imported
        # before the fix is applied, and torch in particular would load the
        # OpenMP runtime while the environment is still unset.
        imported = set()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported, {"src"}, f"the hook imports {sorted(imported)}")

    def test_the_hooks_module_is_bundled(self):
        # It is imported by a hook rather than by the app, so the analysis
        # needs telling; without this the frozen app loses the fix silently.
        self.assertIn("src.app_qt.runtime", SPEC.read_text(encoding="utf-8"))


class BundledOpenMPTests(unittest.TestCase):
    """Exactly one OpenMP runtime may ship. Two in one process is the crash."""

    CANDIDATES = (
        PROJECT_ROOT / "dist" / "app" / "IntelligentOCR",
        PROJECT_ROOT / "dist" / "IntelligentOCR",
    )

    def test_only_one_openmp_runtime_is_in_the_bundle(self):
        bundle = next((path for path in self.CANDIDATES if path.exists()), None)
        if bundle is None:
            self.skipTest("no build to inspect; run scripts/build_release.py first")
        found = sorted(
            path.name.lower() for path in bundle.rglob("*.dll")
            if any(mark in path.name.lower() for mark in ("iomp", "gomp", "vcomp"))
        )
        # libiompstubs5md.dll is a stub torch loads when OpenMP is off; it
        # starts no threads and is not a second runtime.
        real = [name for name in found if "stubs" not in name]
        self.assertEqual(
            len(real), 1,
            f"expected one OpenMP runtime in {bundle}, found {found}",
        )


if __name__ == "__main__":
    unittest.main()
