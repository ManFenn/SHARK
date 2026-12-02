from __future__ import annotations

import argparse
from fnmatch import fnmatch
from importlib.resources import files
import json
from pathlib import Path


MODEL_PATTERNS = ["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "README.md", "LICENSE*"]


def asset_manifest() -> dict:
    return json.loads(files("shark").joinpath("assets.json").read_text(encoding="utf-8"))


def download_asset(name: str, root: Path, *, check_only: bool = False, workers: int = 4) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    if workers < 1:
        raise ValueError("workers must be positive")
    config = asset_manifest()[name]
    patterns = config.get("allow_patterns", MODEL_PATTERNS)
    info = HfApi().repo_info(config["repo_id"], repo_type=config["repo_type"], revision=config["revision"], files_metadata=True)
    selected = [item for item in info.siblings if any(fnmatch(item.rfilename, pattern) for pattern in patterns)]
    if not selected:
        raise ValueError("No matching files at the pinned Hugging Face revision")
    if config["repo_type"] == "model" and not any(item.rfilename.endswith(".safetensors") for item in selected):
        raise ValueError("The pinned model has no safetensors weights")
    receipt = {"asset": name, "repo_id": config["repo_id"], "repo_type": config["repo_type"],
               "revision": info.sha, "selected_files": [item.rfilename for item in selected],
               "bytes": sum(item.size or 0 for item in selected), "gated": bool(getattr(info, "gated", False)),
               "downloaded": not check_only}
    if check_only:
        return receipt
    destination = Path(root).expanduser() / name
    snapshot_download(repo_id=config["repo_id"], repo_type=config["repo_type"], revision=info.sha,
                      allow_patterns=patterns, local_dir=str(destination), max_workers=workers)
    (destination / "shark-download.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Pinned Hugging Face assets. Large downloads require --download.")
    parser.add_argument("assets", nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Resolve metadata and sizes only")
    mode.add_argument("--download", action="store_true", help="Explicitly download selected assets")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = asset_manifest()
    if args.list:
        print(json.dumps(manifest, indent=2))
        return
    if not args.assets:
        parser.error("Choose an asset or use --list")
    if any(name not in manifest for name in args.assets):
        parser.error("Unknown asset. See --list for supported names")
    if args.download and args.root is None:
        parser.error("--download requires --root, preferably a large data disk")
    for name in args.assets:
        if not (args.check or args.download):
            print(json.dumps({"asset": name, **manifest[name], "downloaded": False}))
            continue
        try:
            receipt = download_asset(name, args.root or Path("."), check_only=not args.download, workers=args.workers)
        except Exception as error:
            # Do not echo HTTP authorization headers or credentials in exceptions.
            parser.exit(1, f"{name}: download failed ({type(error).__name__}). Check connectivity and HF access.\n")
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
