"""The reader child process: its contract, and the line it must not cross.

Inference was moved out of the GUI process because the packaged app died with
0xc0000374 inside the first inference of a page, on the worker thread, with a
window on screen - and the same executable read the same page cleanly with no
display. The split only helps if the child really is free of Qt and the parent
really does survive its death, so both are tested here rather than assumed.

These tests do not load the model: that is minutes and 1.5 GB. The build gate
(``scripts/build_release.py``) drives the real child in the real build.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_qt import infer_child  # noqa: E402
from src.app_qt.child_reader import (  # noqa: E402
    ChildReader,
    ChildRecognizer,
    ReaderError,
    child_environment,
    launch_command,
)


class NoQtInTheChildTests(unittest.TestCase):
    """The one rule the split depends on."""

    def test_importing_the_child_does_not_import_qt(self) -> None:
        code = (
            "import sys; sys.path.insert(0, r'%s');"
            "import src.app_qt.infer_child;"
            "print([m for m in sys.modules if m.startswith(('PySide6', 'shiboken'))])"
            % PROJECT_ROOT
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                                text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr[-800:])
        self.assertEqual(result.stdout.strip(), "[]", "Qt reached the child process")

    def test_the_entry_point_dispatches_before_importing_qt(self) -> None:
        # --infer must be handled at the top of run_app.py. If Qt were
        # imported first the child would carry the very thing it exists to
        # avoid, and nothing else here would catch it. Read as code, not as
        # text: the file's own docstring says "PySide6" and means nothing by it.
        import ast

        source = (PROJECT_ROOT / "scripts" / "run_app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            self.assertFalse(
                any(name.startswith("PySide6") for name in names),
                f"run_app.py imports Qt at line {node.lineno}; the child would inherit it",
            )

        at_infer = source.index('"--infer"')
        self.assertIn("freeze_support", source[:at_infer])
        self.assertLess(source.index("freeze_support"), at_infer)
        # And the window is only imported after the dispatch has gone past.
        self.assertGreater(source.index("main_window"), at_infer)


class LaunchTests(unittest.TestCase):
    def test_from_source_it_runs_the_script_with_this_interpreter(self) -> None:
        command = launch_command(["--infer-server"])
        self.assertEqual(command[0], sys.executable)
        self.assertTrue(command[1].endswith("run_app.py"), command)
        self.assertEqual(command[-1], "--infer-server")

    def test_frozen_it_re_runs_the_application_itself(self) -> None:
        original = getattr(sys, "frozen", None)
        sys.frozen = True
        try:
            self.assertEqual(launch_command(["--infer"]), [sys.executable, "--infer"])
        finally:
            if original is None:
                del sys.frozen
            else:
                sys.frozen = original

    def test_the_child_does_not_inherit_the_window_s_thread_cap(self) -> None:
        # The window pins torch to one thread as insurance against a crash it
        # can no longer have, since it holds no torch. The child is where the
        # reading happens, and one thread costs it six times the speed:
        # 10.33 s a line against 1.72 s at torch's default.
        import os

        from src.app_qt.runtime import configure_threads

        keep = {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "KMP_DUPLICATE_LIB_OK")}
        try:
            for name in keep:
                os.environ.pop(name, None)
            configure_threads(argv=[])          # as the window does
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "1")
            environment = child_environment()
            self.assertNotIn("OMP_NUM_THREADS", environment)
        finally:
            for name, value in keep.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_a_cap_the_person_set_themselves_is_passed_through(self) -> None:
        import os

        keep = os.environ.get("OMP_NUM_THREADS")
        try:
            os.environ["OMP_NUM_THREADS"] = "3"
            self.assertEqual(child_environment()["OMP_NUM_THREADS"], "3")
        finally:
            if keep is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = keep

    def test_the_child_never_pins_its_own_threads(self) -> None:
        from src.app_qt.runtime import configure_threads, is_reader_child

        self.assertTrue(is_reader_child(["--infer-server"]))
        self.assertTrue(is_reader_child(["--infer", "a.png", "b.json"]))
        self.assertFalse(is_reader_child(["--dev"]))
        env: dict[str, str] = {}
        self.assertEqual(configure_threads(env, argv=["--infer-server"]), {})
        self.assertEqual(env, {})


class OneLogTests(unittest.TestCase):
    """Both processes write one file, so a page reads in order."""

    def setUp(self) -> None:
        from src.app_qt import diagnostics

        self.diagnostics = diagnostics
        self.folder = tempfile.TemporaryDirectory()
        import os

        os.environ["INTELLIGENT_OCR_CACHE"] = self.folder.name
        self.addCleanup(self.folder.cleanup)
        self.addCleanup(lambda: os.environ.pop("INTELLIGENT_OCR_CACHE", None))
        self.addCleanup(diagnostics.stop_logging)

    def test_the_child_is_told_which_log_to_append_to(self) -> None:
        path = self.diagnostics.start_logging("run")
        environment = child_environment()
        self.assertEqual(environment[self.diagnostics.LOG_PATH_ENV], str(path))

    def test_a_process_told_a_log_appends_to_it(self) -> None:
        import os

        path = self.diagnostics.start_logging("run")
        self.diagnostics.LOGGER.info("the window said this")
        self.diagnostics.stop_logging()
        # A second process, standing in for the child.
        os.environ[self.diagnostics.LOG_PATH_ENV] = str(path)
        try:
            again = self.diagnostics.start_logging("infer")
            self.diagnostics.LOGGER.info("the child said this")
            self.diagnostics.stop_logging()
        finally:
            os.environ.pop(self.diagnostics.LOG_PATH_ENV, None)
        self.assertEqual(again, path)
        text = path.read_text(encoding="utf-8")
        self.assertIn("the window said this", text)
        self.assertIn("the child said this", text)
        self.assertLess(text.index("the window said this"), text.index("the child said this"))

    def test_the_window_does_not_overwrite_what_the_child_appended(self) -> None:
        # A handler opened "w" keeps its own write position, so the window's
        # next line lands on top of the child's. This is what that looks like.
        import os

        path = self.diagnostics.start_logging("run")
        self.diagnostics.LOGGER.info("window line one")
        with path.open("a", encoding="utf-8") as child:
            child.write("CHILD LINE\n" * 20)
        self.diagnostics.LOGGER.info("window line two")
        self.diagnostics.stop_logging()
        text = path.read_text(encoding="utf-8")
        self.assertEqual(text.count("CHILD LINE"), 20, "the child's lines were overwritten")
        self.assertIn("window line two", text)

    def test_each_process_keeps_its_own_crash_file(self) -> None:
        # Two faulthandlers writing one file would interleave two native
        # tracebacks into nonsense.
        self.diagnostics.start_logging("run")
        crashes = list(self.diagnostics.log_dir().glob("*.crash.log"))
        self.assertEqual(len(crashes), 1)
        import os

        self.assertIn(str(os.getpid()), crashes[0].name)


class _Dead(ChildReader):
    """A reader whose child exits immediately, however it is started."""

    def __init__(self, script: str) -> None:
        super().__init__()
        self.script = script

    def start(self, announce=None) -> None:
        if self.alive:
            return
        import subprocess as sub

        self._errors = self._folder / "child-stderr.log"
        self._process = sub.Popen(
            [sys.executable, "-c", self.script],
            stdin=sub.PIPE, stdout=sub.PIPE,
            stderr=self._errors.open("w", encoding="utf-8"),
            text=True, bufsize=1,
        )
        line = self._await(30.0, want="ready")
        if line != "ready":
            raise ReaderError(self._explain("the recogniser would not start"))


class SurvivingTheChildTests(unittest.TestCase):
    """Every way the child can fail has to arrive as a message, not a crash."""

    def _image(self):
        from PIL import Image

        return Image.new("RGB", (64, 32), "white")

    def test_a_child_that_cannot_start_is_reported(self) -> None:
        reader = _Dead("import sys; sys.stderr.write('no model here'); sys.exit(3)")
        self.addCleanup(reader.stop)
        with self.assertRaises(ReaderError) as caught:
            reader.read_crops([self._image()])
        self.assertIn("Reading failed, please try again", str(caught.exception))

    def test_a_child_that_dies_mid_page_is_reported(self) -> None:
        reader = _Dead(
            "import sys; print('ready', flush=True); sys.stdin.readline(); "
            "sys.stderr.write('boom'); sys.exit(1)"
        )
        self.addCleanup(reader.stop)
        with self.assertRaises(ReaderError) as caught:
            reader.read_crops([self._image()])
        self.assertIn("Reading failed", str(caught.exception))

    def test_a_reply_that_says_it_failed_is_reported(self) -> None:
        script = (
            "import sys, json\n"
            "print('ready', flush=True)\n"
            "line = sys.stdin.readline()\n"
            "request = json.loads(line)\n"
            "open(request['out'], 'w').write(json.dumps({'ok': False, 'error': 'the model fell over'}))\n"
            "print('done ' + request['out'], flush=True)\n"
            "sys.stdin.readline()\n"
        )
        reader = _Dead(script)
        self.addCleanup(reader.stop)
        with self.assertRaises(ReaderError) as caught:
            reader.read_crops([self._image()])
        self.assertIn("the model fell over", str(caught.exception))

    def test_a_short_reply_is_reported_rather_than_silently_losing_a_line(self) -> None:
        script = (
            "import sys, json\n"
            "print('ready', flush=True)\n"
            "request = json.loads(sys.stdin.readline())\n"
            "open(request['out'], 'w').write(json.dumps({'ok': True, 'lines': [None]}))\n"
            "print('done ' + request['out'], flush=True)\n"
            "sys.stdin.readline()\n"
        )
        reader = _Dead(script)
        self.addCleanup(reader.stop)
        with self.assertRaises(ReaderError) as caught:
            reader.read_crops([self._image(), self._image()])
        self.assertIn("1 of 2 lines", str(caught.exception))

    def test_the_message_never_leaks_a_traceback_at_the_person(self) -> None:
        reader = _Dead("import sys; sys.exit(9)")
        self.addCleanup(reader.stop)
        with self.assertRaises(ReaderError) as caught:
            reader.read_crops([self._image()])
        self.assertNotIn("Traceback", str(caught.exception))


class ServerProtocolTests(unittest.TestCase):
    """The server loop, with a stand-in for the model."""

    class _Reader:
        def read_crops(self, crops):
            return [{"text": f"line {index}", "sequence_score": 0.0,
                     "words": [], "beam_texts": []} for index, _ in enumerate(crops)]

        def read_page(self, image, boxes, announce=None):
            return {"ok": True, "lines": []}

    def test_it_answers_each_request_and_stops_when_stdin_closes(self) -> None:
        import io

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "reply.json"
            request = json.dumps({"crops": ["a.png", "b.png"], "out": str(out)})
            original = infer_child.LineReader
            infer_child.LineReader = lambda: ServerProtocolTests._Reader()
            captured = io.StringIO()
            stdout, sys.stdout = sys.stdout, captured
            try:
                code = infer_child.serve(stdin=io.StringIO(request + "\n"))
            finally:
                sys.stdout = stdout
                infer_child.LineReader = original
            self.assertEqual(code, 0)
            self.assertIn("ready", captured.getvalue())
            self.assertIn(f"done {out}", captured.getvalue())
            reply = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(reply["ok"])
            self.assertEqual(len(reply["lines"]), 2)

    def test_a_request_that_blows_up_answers_rather_than_dying(self) -> None:
        import io

        class _Angry:
            def read_crops(self, crops):
                raise RuntimeError("the checkpoint is corrupt")

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "reply.json"
            request = json.dumps({"crops": ["a.png"], "out": str(out)})
            original = infer_child.LineReader
            infer_child.LineReader = lambda: _Angry()
            stdout, sys.stdout = sys.stdout, io.StringIO()
            stderr, sys.stderr = sys.stderr, io.StringIO()
            try:
                code = infer_child.serve(stdin=io.StringIO(request + "\n"))
            finally:
                sys.stdout, sys.stderr = stdout, stderr
                infer_child.LineReader = original
            self.assertEqual(code, 0, "the server must stay up for the next page")
            reply = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(reply["ok"])
            self.assertIn("the checkpoint is corrupt", reply["error"])


class RecognizerAdapterTests(unittest.TestCase):
    """It has to look exactly like the in-process recognizer."""

    def test_it_offers_what_the_pipeline_asks_for(self) -> None:
        from src.application.mvp_pipeline import PresetRecognizer

        for name in ("predict_image", "predict_with_confidence", "supports_confidence"):
            self.assertTrue(hasattr(ChildRecognizer, name), name)
            self.assertTrue(hasattr(PresetRecognizer, name), name)
        self.assertTrue(ChildRecognizer.supports_confidence)


if __name__ == "__main__":
    unittest.main()
