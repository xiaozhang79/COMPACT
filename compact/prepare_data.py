import argparse
import copy
import json
import random
import re
from collections import Counter
from pathlib import Path

from .ratios import RATIOS, RATIO_ASSIGNMENT
from .two_stage import sha256, validate_video_root


CAPTION_PROMPTS = frozenset({
    "Convey the narrative and visual elements of the video in detail.",
    "Illustrate the video's narrative journey, scene by scene, with attention to detail.",
    "Dissect the video's content, explaining each element thoroughly.",
    "Describe every scene and its significance in the video.",
    "Provide an exhaustive description of the video content.",
    "Analyze the video, focusing on its cinematography and narrative structure.",
    "Write an in-depth depiction of the video, covering all its aspects.",
    "Explore the thematic and visual aspects of the video comprehensively.",
    "Detail the video's plot development, character arcs, and thematic elements.",
    "Write a comprehensive depiction of the entire video clip.",
    "Elaborate on all aspects of the video you are viewing.",
    "Share a detailed breakdown of the video's storyline and visuals.",
    "Elaborate on the visual and narrative elements of the video in detail.",
    "Provide a comprehensive analysis of the video's content and themes.",
    "Explain the video's components, including its characters, setting, and plot.",
    "Narrate the video's unfolding events in a descriptive manner.",
    "Walk through the video, detailing its key moments and features.",
    "Characterize each scene of the video using a detailed description.",
    "Offer a detailed interpretation of the video's message and imagery.",
})
EXPECTED = {"caption": 99163, "qa": 111309}


def render_question(record):
    question = record["problem"].strip()
    kind = record["problem_type"]
    if kind == "multiple choice":
        question += "\nOptions:\n" + "\n".join(record["options"])
    instruction = {
        "multiple choice": "Please provide only the single option letter (e.g., A, B, C, D, etc.) directly.",
        "numerical": "Please provide the numerical value directly.",
        "free-form": "Please provide your text answer directly.",
    }[kind]
    return f"{question}\nPlease solve the question using the video. {instruction}"


def final_answer(solution):
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", solution, re.IGNORECASE | re.DOTALL)
    return (match.group(1) if match else solution).strip()


def build_records(stage, source, data_root, video_r1_root):
    original = json.loads(source.read_text())
    if stage == "caption":
        rows = copy.deepcopy(original)
        for index, row in enumerate(rows):
            row["id"] = f"caption_{index}_{row.get('id', '')}"
        return rows, {"caption_excluded": 0, "selection": "all_prepared_captions"}
    rows, excluded, video_count = [], Counter(), 0
    for index, record in enumerate(original):
        if record.get("data_type") != "video":
            continue
        video_count += 1
        if record["problem"].strip() in CAPTION_PROMPTS:
            if record["problem_type"] != "free-form":
                raise ValueError("Description template unexpectedly attached to a non-free-form record")
            excluded[record["problem"].strip()] += 1
            continue
        path = Path(record["path"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unexpected Video-R1 path: {path}")
        video = (video_r1_root / path).relative_to(data_root).as_posix()
        rows.append({
            "id": f"video_r1_{index}_{record['problem_id']}",
            "source_problem_id": record["problem_id"],
            "video": video,
            "conversations": [
                {"from": "human", "value": "<image>\n" + render_question(record)},
                {"from": "gpt", "value": final_answer(record["solution"])},
            ],
            "source": record["data_source"], "problem_type": record["problem_type"],
        })
    if video_count != 116248 or sum(excluded.values()) != 4939 or set(excluded) != CAPTION_PROMPTS:
        raise ValueError(f"Unexpected Video-R1 pool/template counts: videos={video_count}, captions={sum(excluded.values())}")
    return rows, {"video_records": video_count, "caption_excluded": sum(excluded.values()),
                  "caption_exclusion_counts": dict(excluded), "selection": "all_video_qa_no_deduplication"}


def assign_ratios(rows, seed):
    rng = random.Random(seed)
    counts = {ratio: len(rows) // len(RATIOS) + int(i < len(rows) % len(RATIOS))
              for i, ratio in enumerate(RATIOS)}
    labels = [ratio for ratio, count in counts.items() for _ in range(count)]
    rng.shuffle(rows)
    rng.shuffle(labels)
    for row, ratio in zip(rows, labels, strict=True):
        row["compact_target_ratio"] = ratio
    return counts


def validate_rows(rows, root):
    errors, checked = [], set()
    for row in rows:
        relative = Path(row["video"])
        if relative.is_absolute() or ".." in relative.parts:
            errors.append({"id": row["id"], "reason": "unsafe_relative_path", "video": str(relative)})
            continue
        if relative not in checked:
            path = root / relative
            if not path.is_file() or path.stat().st_size == 0:
                errors.append({"id": row["id"], "reason": "missing_or_empty_video", "video": str(relative)})
            checked.add(relative)
        turns = row.get("conversations", [])
        if not turns or turns[0].get("from") != "human" or sum(t.get("value", "").count("<image>") for t in turns) != 1:
            errors.append({"id": row["id"], "reason": "expected_one_video_placeholder_and_user_prompt"})
        if not any(t.get("from") == "gpt" for t in turns) or any(
            t.get("from") not in ("human", "gpt") or not t.get("value", "").strip() for t in turns
        ):
            errors.append({"id": row["id"], "reason": "empty_or_invalid_conversation"})
    return errors, len(checked)


def reuse_prepared(stage, directory, video_root, seed):
    data = directory / f"{stage}_train.json"
    manifest = directory / f"{stage}_manifest.json"
    if not data.exists() and not manifest.exists():
        return False
    if not data.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"Both {data.name} and {manifest.name} are required")
    metadata = json.loads(manifest.read_text())
    if (metadata.get("stage") != stage or metadata.get("total") != EXPECTED[stage]
            or metadata.get("seed") != seed or metadata.get("ratio_assignment") != RATIO_ASSIGNMENT
            or metadata.get("training_sha256") != sha256(data)):
        raise ValueError("Existing training data does not match its manifest or requested configuration")
    validate_video_root(metadata, video_root)
    counts = {float(key): value for key, value in metadata["retention_counts"].items()}
    if (set(counts) != set(RATIOS) or sum(counts.values()) != EXPECTED[stage]
            or max(counts.values()) - min(counts.values()) > 1):
        raise ValueError("Existing training data must use the six uniformly allocated ratios")
    print(f"Using prepared {stage} training data: {data}", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=EXPECTED, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--video-r1-root", type=Path)
    parser.add_argument("--caption-source", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "datasets")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    root = args.data_root.resolve()
    if reuse_prepared(args.stage, args.output_dir, root, args.seed):
        return
    video_r1 = (args.video_r1_root or root / "Video-R1-data").resolve()
    source = ((args.caption_source or root / "LLaVA-Video-178K/train_caption.json")
              if args.stage == "caption" else video_r1 / "Video-R1-260k.json").resolve()
    source_hash = sha256(source)
    rows, selection = build_records(args.stage, source, root, video_r1)
    if len(rows) != EXPECTED[args.stage]:
        raise ValueError(f"Expected {EXPECTED[args.stage]} {args.stage} records, got {len(rows)}")
    errors, unique_videos = validate_rows(rows, root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if errors:
        error_path = args.output_dir / f"{args.stage}_errors.json"
        error_path.write_text(json.dumps(errors, ensure_ascii=False, indent=2) + "\n")
        raise ValueError(f"Data validation failed ({len(errors)} errors); see {error_path}")
    counts = assign_ratios(rows, args.seed)
    output = args.output_dir / f"{args.stage}_train.json"
    temporary = output.with_suffix(".json.part")
    with temporary.open("w") as handle:
        json.dump(rows, handle, ensure_ascii=False)
        handle.write("\n")
    temporary.replace(output)
    source_label = source.relative_to(root).as_posix() if source.is_relative_to(root) else source.name
    manifest = {"stage": args.stage, "source": source_label, "source_sha256": source_hash,
                "training_sha256": sha256(output), "total": len(rows), "unique_videos": unique_videos,
                "video_path_base": ".", "all_files_exist_and_nonempty": True,
                "all_answers_nonempty": True, "full_decode_verified": False,
                "seed": args.seed, "ratio_assignment": RATIO_ASSIGNMENT,
                "retention_counts": counts, "benchmark_deduplication": False,
                "sample_or_video_deduplication": False, "cot_data_used": False, **selection}
    manifest_path = args.output_dir / f"{args.stage}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"stage": args.stage, "samples": len(rows), "retention_counts": counts,
                      "training_file": str(output), "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
