"""List, download, verify and unpack individual private GitHub release assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree(folder):
    """Hash sorted paths and raw file digests. Exclude only generated locks and bytecode."""
    h = hashlib.sha256()
    count = size = 0
    for name, path in entries(folder):
        h.update(name.encode() + b"\0" + bytes.fromhex(sha(path)))
        count += 1
        size += path.stat().st_size
    return dict(files=count, unpacked=size, tree_sha256=h.hexdigest())


def entries(folder):
    for path in sorted(folder.rglob("*"), key=lambda p: p.relative_to(folder).as_posix()):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {path}")
        if not path.is_file() or path.name in (".DS_Store", "writer.lock") or "__pycache__" in path.parts:
            continue
        yield path.relative_to(folder).as_posix(), path


def verify_folder(folder, meta):
    if folder.is_symlink() or not folder.is_dir() or any(meta[k] != v for k, v in tree(folder).items()):
        raise ValueError(f"Unexpected contents: {folder}. Preserve changes and use another --dest.")


def unpack(archive, dest, meta):
    if archive.stat().st_size != meta["bytes"] or sha(archive) != meta["sha256"]:
        raise ValueError(f"Archive size or SHA-256 mismatch: {archive.name}")
    with zipfile.ZipFile(archive) as z:
        files = z.infolist()
        if len(files) != meta["files"] or sum(f.file_size for f in files) != meta["unpacked"]:
            raise ValueError("Unexpected archive contents")
        seen = set()
        for f in files:
            key = f.filename
            path = PurePosixPath(key)
            if (not path.parts or key != path.as_posix() or path.is_absolute() or ".." in path.parts
                    or "\\" in key or PureWindowsPath(key).drive or (os.name == "nt" and ":" in key)
                    or key.casefold() in seen or f.is_dir()
                    or stat.S_ISLNK(f.external_attr >> 16) or f.flag_bits & 1):
                raise ValueError(f"Unsafe member: {key}")
            seen.add(key.casefold())
        for f in files:
            path = dest / f.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(f) as src, path.open("xb") as out:
                shutil.copyfileobj(src, out)
    verify_folder(dest, meta)


def install(info, name, dest, local=None):
    meta = info["packages"][name]
    filename = name + ".zip"
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) or meta["file"] != filename:
        raise ValueError("Bad package name")
    final = dest / name
    if final.exists() or final.is_symlink():
        verify_folder(final, meta)
        print(f"Verified {final}")
        return
    dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        if local is None:
            if not shutil.which("gh"):
                raise SystemExit("Install GitHub CLI and run gh auth login, or use --from-dir PATH.")
            subprocess.run(["gh", "release", "download", info["tag"], "--repo", info["repo"],
                            "--pattern", filename, "--dir", tmp], check=True)
        archive = (local or folder) / filename
        if not archive.is_file():
            raise FileNotFoundError(archive)
        scratch = folder / "unpacked"
        scratch.mkdir()
        unpack(archive, scratch, meta)
        scratch.rename(final)
    print(f"Installed {final} ({meta['files']} files, SHA-256 OK)")


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dest", type=Path, default=ROOT / "assets")
    ap.add_argument("--from-dir", type=Path, help="Directory of manually downloaded ZIPs")
    args = ap.parse_args()
    info = json.loads((ROOT / "assets.json").read_bytes())
    packages = info["packages"]
    if args.list or (not args.names and not args.all):
        for name, meta in packages.items():
            print(f"{name:22s} {meta['bytes'] / (1 << 20):6.2f} MiB  {meta['description']}")
        return
    unknown = set(args.names) - set(packages)
    if unknown:
        ap.error("Unknown package(s): " + ", ".join(sorted(unknown)) + ". See --list.")
    for name in packages if args.all else dict.fromkeys(args.names):
        install(info, name, args.dest.resolve(), args.from_dir)


if __name__ == "__main__":
    main()
