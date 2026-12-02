"""Prepare caption annotations using local videos."""
import argparse
import copy
import json
from pathlib import Path, PurePosixPath

from .two_stage import sha256


SUBSETS = {
    "0_30_s_academic_v0_1": 11985,
    "30_60_s_academic_v0_1": 10514,
    "30_60_s_youtube_v0_1": 19995,
    "1_2_m_academic_v0_1": 4627,
    "1_2_m_youtube_v0_1": 24234,
    "2_3_m_academic_v0_1": 3124,
    "2_3_m_youtube_v0_1": 24685,
}
EXCLUDED = (
    "30_60_s_youtube_v0_1",
    "liwei_youtube_videos/videos/youtube_video_2024/ytb_GqeRnxSuLFI.mp4",
)
OFFICIAL_REVISION = "6d8c562dc26d70042a0d9704d1cae58c94b89098"


def normalized_key(value):
    key = PurePosixPath(value)
    if key.is_absolute() or ".." in key.parts:
        raise ValueError(f"Unsafe annotation video path: {value}")
    parts = key.parts
    if parts and parts[0] == "LLaVA-Video-178K":
        parts = parts[1:]
    return Path(*parts)


def build_caption_source(annotations, data_root, video_roots):
    data_root = data_root.resolve()
    roots = [root.resolve() for root in video_roots]
    if not roots:
        raise ValueError("At least one --video-root is required")
    for root in roots:
        if not root.is_relative_to(data_root):
            raise ValueError("Video roots must be inside --data-root")
    rows, counts, hashes, excluded = [], {}, {}, 0
    for subset, expected in SUBSETS.items():
        source = annotations / f"{subset}_cap_processed.json"
        original = json.loads(source.read_text())
        if len(original) != expected:
            raise ValueError(f"Unexpected annotation count for {subset}: {len(original)} != {expected}")
        hashes[source.name] = sha256(source)
        counts[subset] = 0
        for record in original:
            key = normalized_key(record["video"])
            if (subset, key.as_posix()) == EXCLUDED:
                excluded += 1
                continue
            matches = [root / key for root in roots if (root / key).is_file() and (root / key).stat().st_size > 0]
            if not matches:
                raise FileNotFoundError(f"Missing caption video: {subset}/{key}")
            path = matches[0].resolve()
            if not path.is_relative_to(data_root):
                raise ValueError(f"Video resolves outside --data-root: {key}")
            if not any(turn.get("from") == "gpt" and turn.get("value", "").strip()
                       for turn in record["conversations"]):
                raise ValueError(f"Empty caption: {key}")
            row = copy.deepcopy(record)
            row["video"] = path.relative_to(data_root).as_posix()
            rows.append(row)
            counts[subset] += 1
    if excluded != 1 or len(rows) != sum(SUBSETS.values()) - 1:
        raise ValueError("Caption count or the documented single exclusion did not match")
    return rows, {"revision": OFFICIAL_REVISION, "total": len(rows), "counts_by_subset": counts,
                  "annotation_sha256": hashes, "excluded": {"subset": EXCLUDED[0], "video": EXCLUDED[1],
                  "reason": "Unavailable in the official video archives used for data preparation"},
                  "all_files_exist_and_nonempty": True, "full_decode_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".audit.json").exists():
        raise FileExistsError("Refusing to overwrite an existing caption source or audit")
    rows, audit = build_caption_source(args.annotations, args.data_root, args.video_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.part")
    temporary.write_text(json.dumps(rows, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    audit["output_sha256"] = sha256(args.output)
    args.output.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Prepared {len(rows)} caption pairs: {args.output}")


if __name__ == "__main__":
    main()
