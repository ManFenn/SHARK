"""Dispatch arguments to the unchanged experiment scripts."""
from __future__ import annotations

from pathlib import Path
import runpy
import sys


def main():
    args = sys.argv[1:]
    import experiments
    folder = Path(experiments.__file__).parent
    scripts = sorted(path.stem for path in folder.glob("*.py") if path.name != "__init__.py")
    if not args or args[0] in {"-h", "--help", "--list"}:
        print("SHARK original experiment scripts\n\nUsage  shark run SCRIPT [original arguments]\n")
        print("\n".join(scripts))
        return
    if len(args) < 2 or args[0] != "run" or args[1] not in scripts:
        raise SystemExit("Use shark --list to select an original experiment script")
    sys.path.insert(0, str(folder))
    sys.argv = [args[1] + ".py", *args[2:]]
    runpy.run_module("experiments." + args[1], run_name="__main__")


if __name__ == "__main__":
    main()
