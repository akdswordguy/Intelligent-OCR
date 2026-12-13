"""The KIRA.OCR name, its pictures, and the launch animation.

The splash is the one piece of this app that runs before anything else and can
therefore stop it starting. Most of what is checked here is that it gives up:
a missing animation, an unplayable one, and one that never reaches its last
frame all have to end with the window on screen.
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

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtGui import QMovie  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from src.app_qt import branding, splash as splash_module  # noqa: E402


class NameTests(unittest.TestCase):
    def test_the_user_facing_name_is_kira_ocr(self) -> None:
        self.assertEqual(branding.APP_NAME, "KIRA.OCR")

    def test_the_window_title_carries_it(self) -> None:
        source = (PROJECT_ROOT / "src" / "app_qt" / "main_window.py").read_text(encoding="utf-8")
        self.assertIn("self.setWindowTitle(APP_NAME", source)
        self.assertNotIn('setWindowTitle("Intelligent OCR', source)

    def test_nothing_internal_was_renamed_with_it(self) -> None:
        """The logger and the download cache must keep their old names.

        Renaming the cache would hide a user's already-downloaded 1.5 GB model
        from the app that downloaded it; renaming the logger would orphan the
        log files support asks people for.
        """
        diagnostics = (PROJECT_ROOT / "src" / "app_qt" / "diagnostics.py").read_text(encoding="utf-8")
        self.assertIn("intelligent_ocr", diagnostics)
        store = (PROJECT_ROOT / "src" / "app_qt" / "model_store.py").read_text(encoding="utf-8")
        self.assertIn('"IntelligentOCR"', store)


class AssetPathTests(unittest.TestCase):
    def test_every_branding_file_is_in_the_repository(self) -> None:
        for name in ("icon.ico", "logo.png", "logo@2x.png", "kira-splash.gif"):
            with self.subTest(name=name):
                self.assertTrue(branding.asset_path(name).is_file(),
                                f"{name} is missing from {branding.asset_root()}")

    def test_from_source_it_resolves_inside_the_checkout(self) -> None:
        self.assertEqual(branding.asset_root(), PROJECT_ROOT / "assets")

    def test_frozen_it_resolves_inside_the_unpacked_bundle(self) -> None:
        """A frozen build must not look beside the executable for these.

        ``config.PROJECT_ROOT`` points there, because that is where the model
        is kept, but the pictures ship inside the bundle - so the two roots
        differ and the icon would not be found if they were conflated.
        """
        self.assertFalse(hasattr(sys, "_MEIPASS"))
        sys._MEIPASS = str(Path("C:/somewhere/_MEI12345"))  # noqa: SLF001
        try:
            self.assertEqual(branding.asset_root(), Path("C:/somewhere/_MEI12345") / "assets")
            self.assertEqual(branding.asset_path("icon.ico").name, "icon.ico")
        finally:
            del sys._MEIPASS  # noqa: SLF001


class MovieLoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_a_missing_animation_is_not_an_error(self) -> None:
        self.assertIsNone(splash_module.load_movie(PROJECT_ROOT / "assets" / "nope.gif"))

    def test_an_unplayable_animation_is_not_an_error(self) -> None:
        bad = Path(self.enterContext(__import__("tempfile").TemporaryDirectory())) / "broken.gif"
        bad.write_bytes(b"GIF89a this is not really a gif")
        self.assertIsNone(splash_module.load_movie(bad))

    def test_the_real_animation_loads_and_has_frames(self) -> None:
        movie = splash_module.load_movie()
        self.assertIsNotNone(movie)
        self.assertGreater(movie.frameCount(), 1,
                           "a one-frame splash cannot animate")


class SplashBehaviourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _splash(self) -> splash_module.Splash:
        movie = splash_module.load_movie()
        self.assertIsNotNone(movie)
        widget = splash_module.Splash(movie)
        self.addCleanup(widget.close)
        return widget

    def test_it_announces_the_end_once_only(self) -> None:
        widget = self._splash()
        seen = []
        widget.finished.connect(lambda: seen.append(1))
        widget._announce()  # noqa: SLF001
        widget._announce()  # noqa: SLF001
        self.assertEqual(seen, [1])

    def test_it_stops_on_the_last_frame_rather_than_looping(self) -> None:
        widget = self._splash()
        total = widget._movie.frameCount()  # noqa: SLF001
        seen = []
        widget.finished.connect(lambda: seen.append(1))

        widget._on_frame(0)  # noqa: SLF001
        self.assertEqual(seen, [], "it ended on the first frame")
        widget._on_frame(total - 1)  # noqa: SLF001
        self.assertEqual(seen, [1], "it did not end on the last frame")

    def test_an_unknown_frame_count_waits_for_the_timer_instead(self) -> None:
        """``frameCount`` is 0 for some encoders; there is then no last frame."""
        widget = self._splash()
        widget._movie = QMovie()  # an empty movie reports 0 frames  # noqa: SLF001
        seen = []
        widget.finished.connect(lambda: seen.append(1))
        widget._on_frame(0)  # noqa: SLF001
        self.assertEqual(seen, [], "it ended without ever reaching a last frame")

    def test_the_safety_timer_ends_it_whatever_the_animation_does(self) -> None:
        widget = self._splash()
        seen = []
        widget.finished.connect(lambda: seen.append(1))
        # The real timer is SAFETY_MS; drive the same path on a short one.
        QTimer.singleShot(1, widget._announce)  # noqa: SLF001
        deadline = QTimer()
        deadline.setSingleShot(True)
        deadline.start(500)
        while not seen and deadline.isActive():
            self.app.processEvents()
        self.assertEqual(seen, [1])

    def test_the_safety_timer_is_longer_than_the_minimum_wait(self) -> None:
        """Otherwise the splash could be asked to leave before it may."""
        self.assertGreater(splash_module.SAFETY_MS, splash_module.MINIMUM_MS)

    def test_fading_out_closes_the_splash_and_calls_on(self) -> None:
        widget = self._splash()
        widget.show()
        called = []
        widget.fade_out(lambda: called.append(1))
        deadline = QTimer()
        deadline.setSingleShot(True)
        deadline.start(2000)
        while not called and deadline.isActive():
            self.app.processEvents()
        self.assertEqual(called, [1], "the window was never shown")
        self.assertFalse(widget.isVisible())


class LaunchOrderTests(unittest.TestCase):
    """Read ``run`` as code: the splash must not touch the headless paths."""

    def setUp(self) -> None:
        source = (PROJECT_ROOT / "src" / "app_qt" / "main_window.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        self.run = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "run")
        self.lines = source.splitlines()

    def test_the_self_test_returns_before_the_splash_is_built(self) -> None:
        returns = [node.lineno for node in ast.walk(self.run)
                   if isinstance(node, ast.Return)
                   and isinstance(node.value, ast.Call)
                   and getattr(node.value.func, "id", "") == "run_selftest"]
        splashes = [node.lineno for node in ast.walk(self.run)
                    if isinstance(node, ast.Call)
                    and getattr(node.func, "id", "") == "show_splash"]
        self.assertEqual(len(returns), 1, "run_selftest is not called exactly once")
        self.assertEqual(len(splashes), 1, "show_splash is not called exactly once")
        self.assertLess(returns[0], splashes[0],
                        "--selftest would play the splash: there is no display and nobody to see it")

    def test_a_missing_animation_still_shows_the_window(self) -> None:
        """Both branches of ``show_splash() is None`` must call ``window.show``."""
        body = "\n".join(self.lines[self.run.lineno - 1:])
        self.assertIn("if splash is None:", body)
        self.assertGreaterEqual(body.count("window.show"), 2,
                                "one of the launch paths never shows the window")

    def test_the_reader_child_never_reaches_this_module(self) -> None:
        """--infer is dispatched in run_app.py before Qt, splash included."""
        source = (PROJECT_ROOT / "scripts" / "run_app.py").read_text(encoding="utf-8")
        dispatch = source.index("--infer")
        window = source.index("main_window")
        self.assertLess(dispatch, window)


class SplashIsTorchFreeTests(unittest.TestCase):
    def test_the_splash_imports_no_torch(self) -> None:
        """It runs in the window process, which must stay free of torch."""
        source = (PROJECT_ROOT / "src" / "app_qt" / "splash.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        self.assertFalse([name for name in imported if name.split(".")[0] == "torch"],
                         f"torch reached the window process through splash.py: {imported}")


class PackagingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = (PROJECT_ROOT / "packaging" / "intelligent_ocr.spec").read_text(encoding="utf-8")

    def test_the_assets_folder_ships_in_the_bundle(self) -> None:
        self.assertIn('PROJECT_ROOT / "assets"', self.spec)
        self.assertIn('"assets")', self.spec)

    def test_the_executable_is_named_kira_ocr(self) -> None:
        self.assertEqual(self.spec.count('name="KiraOCR"'), 2,
                         "both the EXE and the COLLECT need the new name")
        self.assertNotIn('name="IntelligentOCR"', self.spec)

    def test_the_executable_carries_the_icon(self) -> None:
        self.assertIn('icon=str(PROJECT_ROOT / "assets" / "icon.ico")', self.spec)

    def test_the_build_script_and_the_spec_agree_on_the_name(self) -> None:
        """A mismatch here passes the build and fails the gate."""
        build = (PROJECT_ROOT / "scripts" / "build_release.py").read_text(encoding="utf-8")
        self.assertIn('app / "KiraOCR.exe"', build)
        self.assertIn('out / "KiraOCR"', build)
        self.assertNotIn('"IntelligentOCR.exe"', build)


if __name__ == "__main__":
    unittest.main()
