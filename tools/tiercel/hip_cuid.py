"""Supply a distinct, path-independent clang ID for each pinned HIP compilation."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys


def unit_id(build, args):
    # Clang hashes the full command line by default, including CMake's absolute
    # source paths. A different ID is needed for each translation unit even
    # when several files contain the same static device symbol.
    root = str(Path(build).resolve()) + os.sep
    canonical = (arg.replace(root, "./") for arg in args)
    return hashlib.sha256(os.fsencode("\0".join(canonical))).hexdigest()[:16]


if __name__ == "__main__":
    build, compiler, *args = sys.argv[1:]
    os.execvp(compiler, [compiler, "-cuid=" + unit_id(build, args), *args])
