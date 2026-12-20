#!/usr/bin/env python3
"""Install or verify the pinned, public V3 Whisper/CT2 asset in local storage."""
import argparse
import hashlib
from pathlib import Path
import tempfile

REPOSITORY = "deepdml/faster-whisper-large-v3-turbo-ct2"
REVISION = "4df90f75321148c3a29a9e2351b7ddf8f5b115a8"
MODEL_SHA256 = "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"
FILES = ("config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json")


def check(root: Path) -> None:
    for name in FILES:
        if not (root / name).is_file():
            raise ValueError(f"Missing ASR snapshot file: {name}")
    with (root / "model.bin").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError(f"ASR binary hash mismatch: {digest}")
    print(f"Verified model.bin SHA-256: {digest}; sidecar files are present.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--check", action="store_true", help="Check an existing binary and sidecar presence offline.")
    args = p.parse_args()
    dest = args.dest.expanduser().absolute()
    if args.check:
        check(dest)
        return
    if dest.exists() or dest.is_symlink():
        p.error("Destination already exists. Use a fresh directory or --check.")
    from huggingface_hub import snapshot_download
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".whisper-fetch-", dir=dest.parent) as work:
        snapshot = Path(work) / "snapshot"
        snapshot_download(REPOSITORY, revision=REVISION, local_dir=snapshot,
                          allow_patterns=list(FILES), token=False)
        check(snapshot)
        dest.mkdir(exist_ok=False)
        try:
            for name in FILES:
                (snapshot / name).rename(dest / name)
        except BaseException:
            for name in FILES:
                (dest / name).unlink(missing_ok=True)
            dest.rmdir()
            raise
    print(dest)


if __name__ == "__main__":
    main()
