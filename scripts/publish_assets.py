"""Upload the two app assets and the model card to a Hugging Face repository.

    .\\.build-venv\\Scripts\\python.exe scripts\\publish_assets.py --check
    .\\.build-venv\\Scripts\\python.exe scripts\\publish_assets.py --repo <user>/intelligent-ocr-v5

``--check`` says what would be uploaded, from where, to where, and whether you
are logged in - without uploading anything. Run it first.

What it uploads: the two zips built by ``build_release.py --assets``, and
``packaging/MODEL_CARD.md`` as the repository's README. Afterwards it prints the
``base_url`` to paste into ``packaging/assets.json``, and reminds you to rebuild
the app so the bundled manifest carries it.

**Licence.** The checkpoint is fine-tuned on IAM, which is non-commercial
research use only, and that restriction travels with the weights. The model card
states it. This script will not upload without that card present, because
weights published without their terms are the one mistake here that cannot be
taken back.

Authentication is Hugging Face's own: ``huggingface-cli login`` once, or
``HF_TOKEN`` in the environment. No token is read, written or printed here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CARD = PROJECT_ROOT / "packaging" / "MODEL_CARD.md"


def human(count: int) -> str:
    return f"{count / 1e6:,.0f} MB"


def archives(folder: Path) -> list[tuple[Path, int]]:
    """The asset archives the manifest names, in the given folder."""
    from src.app_qt.model_store import load_manifest

    _, assets = load_manifest()
    found = []
    for asset in assets:
        path = folder / asset.archive
        found.append((path, asset.bytes))
    return found


def whoami() -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().whoami().get("name")
    except Exception:
        return None


def report(folder: Path, repo: str | None) -> int:
    from src.app_qt.model_store import load_manifest

    base_url, assets = load_manifest()
    ok = True
    print(f"Card:   {CARD}  {'found' if CARD.is_file() else 'MISSING'}")
    ok = ok and CARD.is_file()
    print("Files to upload:")
    for asset, (path, size) in zip(assets, archives(folder)):
        state = "found" if path.is_file() else "MISSING - run build_release.py --assets"
        actual = path.stat().st_size if path.is_file() else 0
        print(f"  {path.name}: {state}, {human(actual)}")
        if path.is_file() and size and actual != size:
            print(f"    manifest says {human(size)}: rebuild the assets, the manifest is stale")
            ok = False
        ok = ok and path.is_file()
        if not asset.sha256:
            print(f"    manifest has no checksum for {asset.name}: run --assets first")
            ok = False
    user = whoami()
    print(f"Logged in as: {user or 'NOT LOGGED IN - run huggingface-cli login, or set HF_TOKEN'}")
    ok = ok and user is not None
    print(f"Target repository: {repo or 'none given (--repo)'}")
    if repo:
        print(f"base_url would become: https://huggingface.co/{repo}/resolve/main")
    print(f"Current base_url in the manifest: {base_url or '(empty)'}")
    return 0 if ok and repo else 1


def publish(folder: Path, repo: str, *, private: bool) -> int:
    from huggingface_hub import HfApi

    if not CARD.is_file():
        print(f"{CARD} is missing. The weights are non-commercial research use only and "
              f"must not be published without the card that says so.")
        return 1
    missing = [path for path, _ in archives(folder) if not path.is_file()]
    if missing:
        print("Missing archives: " + ", ".join(path.name for path in missing))
        print("Run: build_release.py --assets --out <folder>")
        return 1

    api = HfApi()
    print(f"Creating or reusing {repo} (private={private}) ...")
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    api.upload_file(path_or_fileobj=str(CARD), path_in_repo="README.md",
                    repo_id=repo, repo_type="model")
    for path, _ in archives(folder):
        print(f"uploading {path.name} ({human(path.stat().st_size)}) ...")
        api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name,
                        repo_id=repo, repo_type="model")

    base_url = f"https://huggingface.co/{repo}/resolve/main"
    print(f"\nDone: https://huggingface.co/{repo}")
    print(f'Set "base_url": "{base_url}" in packaging/assets.json, then rebuild the app')
    print("so the bundled manifest carries it.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="folder", type=Path, default=PROJECT_ROOT / "dist" / "assets",
                        help="Folder holding the archives built by build_release.py --assets.")
    parser.add_argument("--repo", help="Hugging Face repository id, e.g. user/intelligent-ocr-v5.")
    parser.add_argument("--private", action="store_true", help="Create the repository private.")
    parser.add_argument("--check", action="store_true", help="Report only; upload nothing.")
    args = parser.parse_args(argv)
    if args.check or not args.repo:
        return report(args.folder, args.repo)
    return publish(args.folder, args.repo, private=args.private)


if __name__ == "__main__":
    raise SystemExit(main())
