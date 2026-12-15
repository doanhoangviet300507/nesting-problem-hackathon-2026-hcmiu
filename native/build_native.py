"""One-command cross-platform builder for the C++20 native core (solver/_native.so)."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path


def build_native() -> Path:
    root = Path(__file__).resolve().parent.parent
    src = root / "native" / "bindings.cpp"
    sys_name = platform.system()
    ext = ".dll" if sys_name == "Windows" else (".dylib" if sys_name == "Darwin" else ".so")
    out = root / "solver" / f"_native{ext}"

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError(
            "No C++ compiler (g++ or clang++) found on PATH. "
            "The solver will automatically fall back to pure NumPy/SciPy."
        )

    cmd = [
        compiler,
        "-O3",
        "-std=c++20",
        "-shared",
        "-fPIC",
        f"-I{root / 'native'}",
        str(src),
        "-o",
        str(out),
    ]
    print("Building native C++20 core:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Successfully built {out}")
    return out


if __name__ == "__main__":
    try:
        build_native()
    except Exception as exc:
        print(f"Native build skipped/failed: {exc}", file=sys.stderr)
        sys.exit(1)
