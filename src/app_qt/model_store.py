"""Where the model lives, and how it gets there on first run.

The app needs two large things that cannot go in a git repository or inside a
PyInstaller bundle: the recognition checkpoint (1,544 MB) and the language model
the correction passes share (205 MB). Together they are more than the app's own
code by a factor of two, and more than GitHub Releases will take in one file.

So they are **assets**: published once as two zips, fetched on first run into a
cache folder under the user's own profile, and verified by SHA-256 before they
are used. Three places are searched, in this order:

1. ``INTELLIGENT_OCR_CACHE`` or the default cache folder - where a first run
   puts them;
2. beside the executable, the layout ``src.config`` describes - so a single
   folder with everything in it still works, with no download at all;
3. nowhere: the app asks to download them.

A download is **not** silent and **not** assumed to succeed. The caller gets
byte-level progress, and a failure names the asset, the URL and the folder to
drop it into by hand, because a 1.5 GB download over a poor connection is the
most likely thing in this whole app to go wrong.

No Qt in here: the app, the tests and the build script all use it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

MARKER = ".asset.json"  # written inside an installed asset: what it is and its hash
CHUNK = 1 << 20  # 1 MiB: big enough that progress is cheap, small enough to feel live

#: Seconds to wait for the connection, and for each read, before giving up.
#: Without one, ``urlopen`` blocks for ever on a connection that goes quiet,
#: and a caller with no progress to show cannot tell that from a slow file -
#: which is exactly how a 14-minute download got reported as a hang. Generous,
#: because the CDN can take a few seconds to produce the first block of a
#: large object, and a timeout that fires on a working download is worse than
#: none at all.
TIMEOUT_SECONDS = 60.0

Progress = Callable[[int, int], None]


def periodic(report: Callable[[str], None], *, every_seconds: float = 10.0,
             clock: Callable[[], float] | None = None) -> Progress:
    """A progress callback that says how it is going, now and then.

    A 1.5 GB download is minutes of silence otherwise, and silence from a
    windowless process is indistinguishable from a hang - the thing this whole
    module is most likely to be blamed for. Throttled by time rather than by
    byte count so the rate of messages does not depend on the connection.
    """
    import time as _time

    now = clock or _time.monotonic
    state = {"started": None, "last": None, "total": None, "done": 0}

    def announce(done: int, total: int) -> None:
        moment = now()
        # One reporter is shared by every asset in a run, so the clock has to
        # restart when a new transfer does - otherwise the second download is
        # timed from the first one's start and reports a rate several times too
        # low, with an estimate to match. Measured at 0.4 MB/s for a file that
        # was moving at seven.
        fresh = state["started"] is None or total != state["total"] or done < state["done"]
        state["total"] = total
        state["done"] = done
        if fresh:
            state["started"] = moment
            state["last"] = moment
            report(f"0 of {total / 1e6:,.0f} MB")
            return
        if done < total and moment - state["last"] < every_seconds:
            return
        state["last"] = moment
        elapsed = max(moment - state["started"], 1e-6)
        rate = done / 1e6 / elapsed
        share = f"{100 * done / total:.0f}%" if total else "?"
        left = ""
        if rate > 0 and total > done:
            left = f", about {(total - done) / 1e6 / rate / 60:.0f} min left"
        report(f"{done / 1e6:,.0f} of {total / 1e6:,.0f} MB ({share}) "
               f"at {rate:,.1f} MB/s{left}")

    return announce


@dataclass(frozen=True)
class Asset:
    """One downloadable thing: a zip that unpacks to one folder."""

    name: str  # what to call it to a person: "the handwriting model"
    install_as: str  # path under the root, e.g. outputs/checkpoints/.../best_model
    archive: str  # file name at the publishing URL
    sha256: str  # of the archive
    bytes: int  # of the archive, for progress and for the size shown before asking

    @property
    def label(self) -> str:
        return f"{self.name} ({self.bytes / 1e6:,.0f} MB)"


def manifest_path() -> Path:
    """Where ``assets.json`` is, in a checkout and in a frozen build.

    In a build it is a data file inside the bundle (``sys._MEIPASS``), not beside
    the executable: it belongs to the app's version, unlike the model, which is
    data the user keeps.
    """
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        return base / "packaging" / "assets.json"
    return Path(__file__).resolve().parents[2] / "packaging" / "assets.json"


MANIFEST = manifest_path()


def load_manifest(path: Path | None = None) -> tuple[str, list[Asset]]:
    """The publishing base URL and the assets, from ``packaging/assets.json``.

    ``INTELLIGENT_OCR_BASE_URL`` overrides the URL, so an installed app can be
    pointed at a mirror, a local copy of the archives or a company file share
    without being rebuilt. The checksums are not overridable: where the files
    come from is a deployment choice, whether they are the right files is not.
    """
    data = json.loads(Path(path or manifest_path()).read_text(encoding="utf-8"))
    assets = [Asset(**entry) for entry in data["assets"]]
    return os.environ.get("INTELLIGENT_OCR_BASE_URL") or data.get("base_url", ""), assets


def cache_root() -> Path:
    """Where downloaded assets are kept, per user, between runs and versions.

    Under the user's own profile, not Program Files: an installed app must not
    need administrator rights to fetch its model, and a model is data, not code.
    """
    override = os.environ.get("INTELLIGENT_OCR_CACHE")
    if override:
        return Path(override).expanduser().resolve()
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / "IntelligentOCR"
    return Path.home() / ".cache" / "intelligent-ocr"


def installed_at(asset: Asset) -> Path | None:
    """Where this asset already is, or None. Cache first, then beside the app."""
    candidates = [cache_root() / asset.install_as]
    from src.config import PROJECT_ROOT

    candidates.append(PROJECT_ROOT / asset.install_as)
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.iterdir()):
            return candidate
    return None


def resolve(asset: Asset) -> Path:
    """Where to load this asset from, downloaded or not. Raises if it is absent."""
    found = installed_at(asset)
    if found is None:
        raise FileNotFoundError(
            f"{asset.name} is not installed. Expected it in {cache_root() / asset.install_as} "
            f"or beside the application."
        )
    return found


def missing(assets: Iterable[Asset]) -> list[Asset]:
    return [asset for asset in assets if installed_at(asset) is None]


def total_bytes(assets: Sequence[Asset]) -> int:
    return sum(asset.bytes for asset in assets)


class AssetError(RuntimeError):
    """A download or check that failed, phrased for the person who sees it."""


def _verify(path: Path, asset: Asset) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    if digest.hexdigest() != asset.sha256:
        raise AssetError(
            f"{asset.name} downloaded but does not match its checksum, so it was not "
            f"installed. This usually means the download was cut short; try again."
        )


def download(
    asset: Asset,
    base_url: str,
    *,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Fetch, check and unpack one asset. Returns where it was installed.

    Nothing lands in the cache until the checksum matches: the download goes to
    a temporary file and the unpacked folder is moved into place at the end. A
    half-downloaded model that looked installed would be worse than none, since
    the app would load it and fail somewhere deep in the recogniser.
    """
    if not base_url:
        raise AssetError(
            f"{asset.name} is not installed and no download location is configured. "
            f"Put it in {cache_root() / asset.install_as}."
        )
    url = base_url.rstrip("/") + "/" + asset.archive
    target = cache_root() / asset.install_as
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ocr-asset-", dir=str(target.parent)) as scratch:
        archive = Path(scratch) / asset.archive
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
                declared = int(response.headers.get("Content-Length") or asset.bytes)
                done = 0
                if progress is not None:
                    progress(0, declared)
                with archive.open("wb") as handle:
                    while True:
                        if cancelled is not None and cancelled():
                            raise AssetError(f"The download of {asset.name} was stopped.")
                        block = response.read(CHUNK)
                        if not block:
                            break
                        handle.write(block)
                        done += len(block)
                        if progress is not None:
                            progress(done, declared)
        except urllib.error.URLError as error:
            raise AssetError(
                f"{asset.name} could not be downloaded from {url} ({error.reason}). "
                f"Download it by hand and unpack it into {target}."
            ) from error
        except TimeoutError as error:
            # A read that stalls raises this rather than URLError, and left
            # uncaught it would reach the caller as a bare timeout with no URL
            # in it and nothing to do about it.
            raise AssetError(
                f"{asset.name} stopped downloading from {url} with nothing received for "
                f"{TIMEOUT_SECONDS:.0f} seconds. Try again, or download it by hand and "
                f"unpack it into {target}."
            ) from error

        _verify(archive, asset)
        unpacked = Path(scratch) / "unpacked"
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(unpacked)
        # The zip holds the folder's contents, so install exactly one level.
        inner = unpacked
        entries = list(unpacked.iterdir())
        if len(entries) == 1 and entries[0].is_dir():
            inner = entries[0]
        (inner / MARKER).write_text(
            json.dumps({"name": asset.name, "sha256": asset.sha256, "bytes": asset.bytes}),
            encoding="utf-8",
        )
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(inner), str(target))
    return target


def ensure(
    assets: Sequence[Asset],
    base_url: str,
    *,
    announce: Callable[[str], None] | None = None,
    progress: Progress | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Path]:
    """Make every asset available, downloading only what is absent."""
    places: dict[str, Path] = {}
    outstanding = missing(assets)
    for index, asset in enumerate(assets):
        if asset in outstanding and announce is not None:
            announce(f"Downloading {asset.label} - {index + 1} of {len(assets)}")
        if asset in outstanding:
            places[asset.name] = download(
                asset, base_url, progress=progress, cancelled=cancelled
            )
        else:
            places[asset.name] = resolve(asset)
    return places


# --------------------------------------------------------------- publishing

def build_archive(source: Path, archive: Path) -> Asset:
    """Zip one asset folder and describe it, for the manifest.

    Deflate at its default level, not stored: safetensors weights compress by
    only a few percent, but the LM's npy arrays compress well, and one code path
    for both is worth more than the seconds saved.
    """
    source, archive = Path(source), Path(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for item in sorted(source.rglob("*")):
            if item.is_file() and item.name != MARKER:
                bundle.write(item, item.relative_to(source).as_posix())
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return Asset(
        name=source.name,
        install_as=source.name,
        archive=archive.name,
        sha256=digest.hexdigest(),
        bytes=archive.stat().st_size,
    )
