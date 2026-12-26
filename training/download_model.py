"""Fetch only the two pinned JetLM weight shards. Tokenizer and model code come from this release."""
import argparse
from pathlib import Path

from prepare import HERE, ROOT, MODEL, check, read, verify_files


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, default=ROOT / "models" / MODEL)
    ap.add_argument("--check", action="store_true", help="Verify local shards without a network connection")
    args = ap.parse_args()
    info = read(HERE / "checksums/model.json")
    folder = args.weights.resolve()
    if not args.check:
        from huggingface_hub import hf_hub_download
        for name in info["sha256"]:
            if (folder / name).exists():
                check((folder / name).is_file(), f"Unexpected directory {name}")
                continue
            hf_hub_download(repo_id=info["repo"], filename=name, revision=info["revision"], local_dir=folder)
    verify_files(folder, info["sha256"])
    print(f"Verified {info['repo']} @ {info['revision']} in {folder}")


if __name__ == "__main__":
    main()
