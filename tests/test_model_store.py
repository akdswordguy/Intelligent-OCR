"""First-run asset download: the fetch, the checksum, and every way it can fail.

The real archives are 1.5 GB, so these tests build tiny ones and serve them over
``file://`` URLs - which exercises the same urllib path as an HTTPS download,
including the progress accounting. What is actually being tested is the
behaviour that matters on a bad connection: a download that is cut short, or
corrupted, or cancelled, must leave nothing installed, because a half-installed
model would be loaded and fail somewhere deep in the recogniser.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_qt import model_store  # noqa: E402
from src.app_qt.model_store import Asset, AssetError  # noqa: E402


class ManifestTests(unittest.TestCase):
    def test_the_shipped_manifest_names_both_assets(self) -> None:
        base_url, assets = model_store.load_manifest()
        self.assertEqual(len(assets), 2)
        installs = [asset.install_as for asset in assets]
        self.assertTrue(any("checkpoints" in path for path in installs), installs)
        self.assertTrue(any("lm" in path for path in installs), installs)
        self.assertIsInstance(base_url, str)

    def test_the_manifest_is_looked_for_inside_a_frozen_bundle(self) -> None:
        """Beside the executable is where the *model* goes; the manifest is code."""
        import sys

        sys.frozen = True
        sys._MEIPASS = str(PROJECT_ROOT / "unpacked")
        try:
            self.assertEqual(
                model_store.manifest_path(),
                PROJECT_ROOT / "unpacked" / "packaging" / "assets.json",
            )
        finally:
            del sys.frozen
            del sys._MEIPASS
        self.assertEqual(model_store.manifest_path(), model_store.MANIFEST)

    def test_the_base_url_can_be_overridden_without_a_rebuild(self) -> None:
        """A mirror or a local copy is a deployment choice; the checksums are not."""
        import os

        os.environ["INTELLIGENT_OCR_BASE_URL"] = "https://example.invalid/mirror"
        try:
            base_url, assets = model_store.load_manifest()
        finally:
            os.environ.pop("INTELLIGENT_OCR_BASE_URL")
        self.assertEqual(base_url, "https://example.invalid/mirror")
        self.assertTrue(all(asset.sha256 for asset in assets), "checksums must still be the file's")

    def test_an_asset_describes_itself_in_megabytes(self) -> None:
        asset = Asset("the handwriting model", "outputs/x", "x.zip", "abc", 1_544_000_000)
        self.assertEqual(asset.label, "the handwriting model (1,544 MB)")


class FetchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="ocr_asset_test_")
        # resolve(): the temporary folder comes back as a Windows 8.3 short path
        # ("ADITYA~1"), and cache_root() resolves, so unresolved comparisons
        # would fail on nothing but the spelling of the same folder.
        self.root = Path(self._dir.name).resolve()
        self.cache = self.root / "cache"
        self.published = self.root / "published"
        self.published.mkdir()
        os.environ["INTELLIGENT_OCR_CACHE"] = str(self.cache)

        source = self.root / "model"
        source.mkdir()
        (source / "config.json").write_text('{"a": 1}', encoding="utf-8")
        (source / "weights.bin").write_bytes(b"x" * 4096)
        self.asset = model_store.build_archive(source, self.published / "model.zip")
        self.asset = Asset(
            name="the handwriting model",
            install_as="outputs/checkpoints/test/best_model",
            archive="model.zip",
            sha256=self.asset.sha256,
            bytes=self.asset.bytes,
        )
        self.base_url = self.published.as_uri()

    def tearDown(self) -> None:
        os.environ.pop("INTELLIGENT_OCR_CACHE", None)
        self._dir.cleanup()

    def test_the_cache_follows_the_environment(self) -> None:
        self.assertEqual(model_store.cache_root(), self.cache.resolve())

    def test_a_download_installs_the_folder_contents(self) -> None:
        where = model_store.download(self.asset, self.base_url)
        self.assertEqual(where, self.cache / self.asset.install_as)
        self.assertEqual(json.loads((where / "config.json").read_text()), {"a": 1})
        self.assertEqual((where / "weights.bin").stat().st_size, 4096)

    def test_an_installed_asset_records_what_it_is(self) -> None:
        where = model_store.download(self.asset, self.base_url)
        marker = json.loads((where / model_store.MARKER).read_text(encoding="utf-8"))
        self.assertEqual(marker["sha256"], self.asset.sha256)

    def test_progress_starts_at_zero_and_reaches_the_total(self) -> None:
        seen: list[tuple[int, int]] = []
        model_store.download(self.asset, self.base_url, progress=lambda d, t: seen.append((d, t)))
        self.assertEqual(seen[0][0], 0)
        self.assertEqual(seen[-1][0], self.asset.bytes)
        self.assertEqual([step for step, _ in seen], sorted(step for step, _ in seen))

    def test_a_wrong_checksum_installs_nothing(self) -> None:
        wrong = Asset(self.asset.name, self.asset.install_as, self.asset.archive,
                      "0" * 64, self.asset.bytes)
        with self.assertRaises(AssetError) as caught:
            model_store.download(wrong, self.base_url)
        self.assertIn("checksum", str(caught.exception))
        self.assertIsNone(model_store.installed_at(wrong))

    def test_a_cancel_installs_nothing(self) -> None:
        with self.assertRaises(AssetError) as caught:
            model_store.download(self.asset, self.base_url, cancelled=lambda: True)
        self.assertIn("stopped", str(caught.exception))
        self.assertFalse((self.cache / self.asset.install_as).exists())

    def test_a_missing_url_says_where_to_put_the_file_by_hand(self) -> None:
        with self.assertRaises(AssetError) as caught:
            model_store.download(self.asset, "")
        self.assertIn(str(self.cache / self.asset.install_as), str(caught.exception))

    def test_an_unreachable_url_names_it_and_the_folder(self) -> None:
        with self.assertRaises(AssetError) as caught:
            model_store.download(self.asset, (self.root / "nowhere").as_uri())
        message = str(caught.exception)
        self.assertIn("could not be downloaded", message)
        self.assertIn("model.zip", message)
        self.assertIn(str(self.cache / self.asset.install_as), message)

    def test_the_download_cannot_wait_for_ever(self) -> None:
        """Without a timeout a quiet connection blocks the app indefinitely.

        This is the defect behind "--selftest --fetch hangs": the download was
        in fact running, but nothing bounded it and nothing reported it, so a
        slow transfer and a dead one looked the same from outside.
        """
        seen = {}
        real = model_store.urllib.request.urlopen

        def spy(url, *args, **kwargs):
            seen.update(kwargs)
            return real(url, *args, **kwargs)

        model_store.urllib.request.urlopen = spy
        try:
            model_store.download(self.asset, self.base_url)
        finally:
            model_store.urllib.request.urlopen = real
        self.assertEqual(seen.get("timeout"), model_store.TIMEOUT_SECONDS)

    def test_a_stalled_download_says_so_instead_of_raising_a_bare_timeout(self) -> None:
        class Stalled:
            headers = {"Content-Length": "4096"}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, _size):
                raise TimeoutError("timed out")

        model_store.urllib.request.urlopen = lambda *a, **k: Stalled()
        try:
            with self.assertRaises(AssetError) as caught:
                model_store.download(self.asset, self.base_url)
        finally:
            import importlib

            importlib.reload(model_store.urllib.request)
        message = str(caught.exception)
        self.assertIn("stopped downloading", message)
        self.assertIn("model.zip", message)
        self.assertIn(str(self.cache / self.asset.install_as), message)

    def test_progress_is_reported_now_and_then_with_a_rate(self) -> None:
        """What makes a long download visibly alive rather than apparently stuck."""
        said = []
        clock = iter([0.0, 1.0, 5.0, 30.0, 60.0])
        report = model_store.periodic(said.append, every_seconds=10.0,
                                      clock=lambda: next(clock))
        report(0, 1_000_000_000)
        report(100_000_000, 1_000_000_000)   # 1 s in: too soon to speak again
        report(200_000_000, 1_000_000_000)   # 5 s in: still too soon
        report(600_000_000, 1_000_000_000)   # 30 s in: due
        report(1_000_000_000, 1_000_000_000)  # finished: always said
        self.assertEqual(len(said), 3, said)
        self.assertIn("0 of 1,000 MB", said[0])
        self.assertIn("60%", said[1])
        self.assertIn("MB/s", said[1])
        self.assertIn("min left", said[1])
        self.assertIn("100%", said[2])
        self.assertNotIn("min left", said[2], "nothing is left when it is done")

    def test_each_asset_is_timed_from_its_own_start(self) -> None:
        """One reporter serves every download in a run, so its clock must restart.

        It did not: the second asset was timed from the first one's start and
        reported 0.4 MB/s for a file moving at about seven, with an estimate to
        match. Caught in the log of the first real first-run fetch.
        """
        said = []
        clock = iter([0.0, 200.0, 201.0, 211.0])
        report = model_store.periodic(said.append, every_seconds=10.0,
                                      clock=lambda: next(clock))
        report(0, 1_400_000_000)              # the big asset starts
        report(1_400_000_000, 1_400_000_000)  # and finishes, 200 s later
        report(0, 87_000_000)                 # a different asset begins
        report(75_000_000, 87_000_000)        # 10 s later: 7.5 MB/s, not 0.4
        self.assertIn("0 of 87 MB", said[2])
        self.assertIn("7.5 MB/s", said[3])

    def test_the_self_test_reports_the_download_rather_than_going_quiet(self) -> None:
        """The fetch path must pass a real announce and a real progress callback."""
        import ast
        import inspect

        from src.app_qt import selftest

        source = inspect.getsource(selftest.run_selftest)
        call = next(
            node for node in ast.walk(ast.parse(source.lstrip()))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "ensure"
        )
        passed = {keyword.arg for keyword in call.keywords}
        self.assertIn("announce", passed)
        self.assertIn("progress", passed)
        for keyword in call.keywords:
            self.assertNotIsInstance(
                keyword.value, ast.Lambda,
                f"{keyword.arg} must not be a lambda that throws the message away",
            )

    def test_a_truncated_download_is_caught_by_the_checksum(self) -> None:
        """The failure mode of a dropped connection, which is the likely one."""
        archive = self.published / "model.zip"
        archive.write_bytes(archive.read_bytes()[: self.asset.bytes // 2])
        with self.assertRaises(AssetError):
            model_store.download(self.asset, self.base_url)
        self.assertIsNone(model_store.installed_at(self.asset))

    def test_ensure_downloads_only_what_is_absent(self) -> None:
        announced: list[str] = []
        model_store.ensure([self.asset], self.base_url, announce=announced.append)
        self.assertEqual(len(announced), 1)
        announced.clear()
        places = model_store.ensure([self.asset], self.base_url, announce=announced.append)
        self.assertEqual(announced, [], "a second run must not download again")
        self.assertEqual(places[self.asset.name], self.cache / self.asset.install_as)

    def test_resolve_refuses_clearly_when_nothing_is_installed(self) -> None:
        absent = Asset("the language model", "outputs/lm/absent", "a.zip", "x", 1)
        with self.assertRaises(FileNotFoundError) as caught:
            model_store.resolve(absent)
        self.assertIn("not installed", str(caught.exception))

    def test_a_copy_beside_the_app_is_used_without_downloading(self) -> None:
        """The single-folder distribution: no cache, no download, same code path."""
        from src.config import PROJECT_ROOT as root

        beside = root / "outputs" / "checkpoints" / "stage1_v5_20261210" / "best_model"
        if not beside.is_dir():
            self.skipTest("the development checkout has no model")
        _, assets = model_store.load_manifest()
        self.assertEqual(model_store.installed_at(assets[0]), beside)

    def test_total_bytes_adds_the_assets_up(self) -> None:
        other = Asset("b", "outputs/b", "b.zip", "y", 10)
        self.assertEqual(model_store.total_bytes([self.asset, other]), self.asset.bytes + 10)


if __name__ == "__main__":
    unittest.main()
