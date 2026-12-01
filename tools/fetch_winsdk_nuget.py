#!/usr/bin/env python3
"""Fetch the Windows SDK 10.0.26100 C++ headers and libraries as NuGet packages, without installing the SDK.

Patched Dawn (-DPLAYGTA6_DAWN_PATCHED=ON, third_party/dawn/patched_dawn.cmake) needs the 10.0.26100 D3D12 headers. This
downloads Microsoft.Windows.SDK.CPP and Microsoft.Windows.SDK.CPP.x64 (pinned by SHA-256) and extracts them into one tree
(~2.5 GB), which -DPLAYGTA6_WINSDK_DIR=<dir> (or the PLAYGTA6_WINSDK_DIR environment variable) then points the Dawn
sub-build at. Nothing is installed system-wide and the default build is unchanged.

  python tools/fetch_winsdk_nuget.py H:/winsdk-26100
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

VERSION = "10.0.26100.6584"
PACKAGES = {
    "microsoft.windows.sdk.cpp": "5d31b38205bdd9ac761b4cb39fbbc6b7209b01c11194324afc674d7d119483a0",
    "microsoft.windows.sdk.cpp.x64": "c29ce7a4641cb37ee32ebb8078cc65cfbabc7025076bcfba869039204b1e960d",
}


def fetch(name: str, sha256: str, dest: Path) -> Path:
    path = dest / f"{name}.{VERSION}.nupkg"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        url = f"https://api.nuget.org/v3-flatcontainer/{name}/{VERSION}/{name}.{VERSION}.nupkg"
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha256:
        raise SystemExit(f"{path.name}: SHA-256 {got} != pinned {sha256}")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir", type=Path, help="target folder (put it on a drive with ~5 GB free)")
    args = ap.parse_args()
    dl = args.dir / "dl"
    dl.mkdir(parents=True, exist_ok=True)
    sdk = args.dir / "sdk"
    for name, sha in PACKAGES.items():
        pkg = fetch(name, sha, dl)
        print(f"extracting {pkg.name}")
        with zipfile.ZipFile(pkg) as z:
            z.extractall(sdk)  # zipfile strips absolute paths and ".." components
    print(f"done: -DPLAYGTA6_WINSDK_DIR={(sdk).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
