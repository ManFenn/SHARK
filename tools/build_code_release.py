"""Build a source-only archive from an explicit allowlist. Never uploads."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]
README_FIGURES = ("assets/shark-overview.png", "assets/shark-inference.png")
TOP_FILES = ("README.md", "README.zh-CN.md", "LICENSE", "NOTICE.md", "pyproject.toml", ".gitignore",
             *README_FIGURES)
PATTERNS = ("shark/**/*.py", "cag/**/*.py", "experiments/*.py", "shark/assets.json",
            "shark/paper-protocol.json", "tests/**/*.py", "docs/*.md",
            "examples/*.py", "tools/*.py", ".github/workflows/*.yml")
SENSITIVE = (
    re.compile(r"\b(?:hf_|ghp_|github_pat_)[A-Za-z0-9_]{20,}\b"),
    re.compile(r"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"),
    re.compile(r"/(?:Users|home|projects)/[A-Za-z0-9_.-]+"),
    re.compile(r"(?im)^\s*(?:password|api_key|access_token)\s*=\s*['\"](?!EMPTY['\"])[^'\"]+['\"]"),
)


def source_files(root: Path) -> list[Path]:
    selected = {root / name for name in TOP_FILES}
    for pattern in PATTERNS:
        selected.update(root.glob(pattern))
    total = 0
    for path in sorted(selected):
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Invalid source file {path.name}")
        if any(parent.is_symlink() for parent in path.parents if parent != root.parent):
            raise ValueError("Symlinks are not permitted in the source archive")
        size = path.stat().st_size
        total += size
        if size > 1_048_576:
            raise ValueError(f"Source file exceeds 1 MiB: {path.name}")
        if path.relative_to(root).as_posix() in README_FIGURES:
            if not path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("README figure must be a PNG")
            continue
        text = path.read_text(encoding="utf-8")
        if any(pattern.search(text) for pattern in SENSITIVE):
            raise ValueError(f"Possible credential in {path.name}")
    if total > 5 * 1_048_576:
        raise ValueError("Source package exceeds 5 MiB")
    return sorted(selected)


def build(destination: Path, root: Path = ROOT) -> dict:
    selected = source_files(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in selected:
            name = path.relative_to(root).as_posix()
            content = path.read_bytes()
            info = zipfile.ZipInfo("SHARK/" + name, date_time=(2026, 12, 2, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)
    temporary.replace(destination)
    return {"files": len(selected), "bytes": destination.stat().st_size}


def main() -> None:
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist/SHARK-code.zip"))
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))


if __name__ == "__main__":
    main()
