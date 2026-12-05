"""Register downloaded GEODES FLATSIM files in a manifest.

GEODES needs a login, so files are fetched by hand (or with the user's own
credentials) into data/raw/. This records product id, version, licence and
checksums so the run is traceable.

    python -m cryon.download --product-id <id> --version <v> data/raw/*.nc
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import get_paths
from .io import write_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--product-id", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--licence", default="CC BY-NC 4.0")
    args = ap.parse_args()
    paths = get_paths().ensure()
    m = write_manifest(args.files, paths.raw / "manifest.json", args.product_id, args.version, args.licence)
    print(f"manifest: {len(m['files'])} files -> {paths.raw / 'manifest.json'}")


if __name__ == "__main__":
    main()
