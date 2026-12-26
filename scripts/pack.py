"""Repack the curated asset directories using fixed ZIP metadata and a detached checksum list."""
import argparse
import json
from pathlib import Path
import stat
import zipfile

from assets import entries, tree, sha

DESCRIPTIONS = {
    "rubrics": "三套独立评分器、终选版和 15 个候选版本",
    "cnk12-samples": "CN K12 数学的发现、校准、监测和留出集",
    "cnk12-replay": "CN K12 七版历史回执与预期结果",
    "countdown-samples": "Countdown 的工作流输入、偏好对和验解记录",
    "countdown-replay": "Countdown 四版历史回执与预期结果",
    "kodcode-samples": "KodCode Easy 复核后的工作流输入和留出集",
    "kodcode-replay": "KodCode 复核轮四版历史回执与预期结果",
    "training-samples": "五套训练首批的 480 份回答与 285 条唯一评分回执",
    "train-gsm8k": "GSM8K 的训练与测试 Parquet、训练标签及摘要",
    "train-math": "MATH 训练、MATH-500 测试 Parquet、训练标签及摘要",
    "model-support": "b32 的分词器、对话模板、权重索引，不含权重",
    "analysis": "历史实验汇总、提示词、配置和离线复算脚本",
    "gsm8k-eval": "GSM8K 27 组评测的 35,613 份回答及判分",
    "math500-eval": "MATH-500 27 组评测的 13,500 份回答及判分",
    "countdown-rollouts": "Countdown 直答和带推理的 24,454 份采样",
    "sudoku-rollouts": "4×4 数独直答和带推理的 26,048 份采样",
    "xlam-blind": "xLAM 零命中组、对照组和扩展盲评输入",
    "spider-blind": "Spider 零命中组、对照组和扩展盲评输入",
}


def pack(folder, archive):
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, path in entries(folder):
            f = zipfile.ZipInfo(name, date_time=(2026, 12, 26, 0, 0, 0))
            f.create_system = 3
            f.external_attr = (stat.S_IFREG | 0o644) << 16
            z.writestr(f, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=7)
    return dict(file=archive.name, bytes=archive.stat().st_size, sha256=sha(archive), **tree(folder))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="Parent directory of the curated packages")
    ap.add_argument("dest", type=Path, help="Empty output directory")
    ap.add_argument("--tag", default="v0.1.0")
    args = ap.parse_args()
    if args.dest.exists() and any(args.dest.iterdir()):
        ap.error("Choose an empty destination")
    if not all((args.source / name).is_dir() for name in DESCRIPTIONS):
        ap.error("All packages are required. See assets.py --list")
    args.dest.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, description in DESCRIPTIONS.items():
        entry = pack(args.source / name, args.dest / (name + ".zip"))
        meta[name] = dict(description=description, **entry)
        print(f"{name}: {entry['files']} files, {entry['bytes']} bytes", flush=True)
    info = dict(repo="1nNoVAt10N/sdar-rubric-rl", tag=args.tag, packages=meta)
    manifest = args.dest / "assets.json"
    manifest.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    sums = "".join(f"{m['sha256']}  {m['file']}\n" for m in meta.values())
    (args.dest / "SHA256SUMS").write_text(sums + f"{sha(manifest)}  assets.json\n")


if __name__ == "__main__":
    main()
