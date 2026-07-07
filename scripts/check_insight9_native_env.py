#!/usr/bin/env python3
"""Check whether the Insight9 native SDK library can be found."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from insight9_native import find_library


def find_hidraw_permissions() -> list[str]:
    lines: list[str] = []
    for path in sorted(Path("/dev").glob("hidraw*")):
        try:
            stat = path.stat()
        except OSError:
            continue
        readable = os.access(path, os.R_OK)
        writable = os.access(path, os.W_OK)
        lines.append(
            f"{path}: mode={oct(stat.st_mode & 0o777)} "
            f"uid={stat.st_uid} gid={stat.st_gid} read={readable} write={writable}"
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default=None, help="Explicit path to libinsight9.so.")
    parser.add_argument("--hidraw", action="store_true", help="Also print /dev/hidraw* permission status.")
    args = parser.parse_args()

    path = find_library(args.library)
    print(f"libinsight9.so: {path}")
    if args.hidraw:
        for line in find_hidraw_permissions():
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
