#!/usr/bin/env python3
"""Convert raw avionics batch manifests into multi-task ms-swift ShareGPT JSONL files."""

import argparse
import glob
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

RENDER_ONLY_PREFIXES = ("fx", "show")
RENDER_ONLY_KEYS = {"theme", "bgMode"}


def extract_operational_state(record: dict[str, Any]) -> dict[str, Any]:
    """Return page name and non-rendering telemetry fields from a manifest record."""
    state = record.get("state", {})
    operational = {
        k: v
        for k, v in state.items()
        if k not in RENDER_ONLY_KEYS and not k.startswith(RENDER_ONLY_PREFIXES)
    }
    return {"page": record["page"], "state": operational}


def build_state_example(record: dict[str, Any], image_path: str) -> dict[str, Any]:
    """Create a full telemetry/state extraction ShareGPT example."""
    target = extract_operational_state(record)
    return {
        "messages": [
            {
                "role": "user",
                "content": (
                    "<image>Identify the avionics display page and extract all visible "
                    "operational telemetry and mode fields as JSON."
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(target, ensure_ascii=False),
            },
        ],
        "images": [image_path],
    }


def build_grounding_example(record: dict[str, Any], image_path: str) -> dict[str, Any]:
    """Create a UI/symbology bounding-box grounding ShareGPT example."""
    boxes = [
        {"label": ann["label"], "bbox_norm": ann["bbox_norm"]}
        for ann in record.get("annotations", [])
    ]
    return {
        "messages": [
            {
                "role": "user",
                "content": (
                    "<image>Locate all avionics display elements and return their labels "
                    "and normalized bounding boxes [x, y, w, h] as a JSON array."
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(boxes, ensure_ascii=False),
            },
        ],
        "images": [image_path],
    }


def format_vqa_pfd(state: dict[str, Any], labels: set[str]) -> tuple[str, str]:
    """Format a PFD-specific VQA question and concise answer."""
    warnings = [w for w in ("stall_warning", "pull_up_cue") if w in labels]
    warn_text = ", ".join(warnings) if warnings else "none"
    q = (
        "<image>Read the primary flight display: what are the flight mode, airspeed, "
        "altitude, heading, pitch, roll, and any active warning cues?"
    )
    a = (
        f"Flight mode is {state.get('flightMode')}. Airspeed is {state.get('airspeed')} kt, "
        f"altitude is {state.get('altitude')} ft, heading is {state.get('heading')}°, "
        f"pitch is {state.get('pitch')}°, and roll is {state.get('roll')}°. "
        f"Active warning cues: {warn_text}."
    )
    return q, a


def format_vqa_nav_hsi(state: dict[str, Any], labels: set[str]) -> tuple[str, str]:
    """Format a NAV/HSI-specific VQA question and concise answer."""
    ils_present = "ils_glideslope" in labels
    q = (
        "<image>Read the navigation/HSI display: what are the heading, selected course, "
        "active waypoint, waypoint distance, wind, and whether ILS glideslope is shown?"
    )
    a = (
        f"Heading is {state.get('heading')}°, course is {state.get('course')}°, "
        f"active waypoint is {state.get('waypointId')} at {state.get('wptDistance')} NM "
        f"(bearing {state.get('wptBearing')}°), wind is {state.get('windDir')}° at "
        f"{state.get('windSpeed')} kt, and ILS glideslope is "
        f"{'shown' if ils_present else 'not shown'}."
    )
    return q, a


def format_vqa_tactical(state: dict[str, Any], labels: set[str]) -> tuple[str, str]:
    """Format a Tactical/Weapons-specific VQA question and concise answer."""
    shoot_cue = "shoot_cue" in labels
    arm = "ARMED" if state.get("masterArm") else "SAFE"
    lock = "locked" if state.get("targetLocked") else "unlocked"
    q = (
        "<image>Read the tactical display: what are the weapon mode, master arm status, "
        "target lock/range, remaining stores, and whether a shoot cue is active?"
    )
    a = (
        f"Weapon mode is {state.get('weaponMode')} with master arm {arm}. "
        f"Target is {lock} at {state.get('targetRange')} NM "
        f"(closure {state.get('closureRate')} kt). Stores: {state.get('ammoCount')} ammo, "
        f"{state.get('missileCount')} missiles, {state.get('chaffFlare')} chaff/flare. "
        f"Shoot cue is {'active' if shoot_cue else 'inactive'}."
    )
    return q, a


def format_vqa_diagnostics(state: dict[str, Any], _labels: set[str]) -> tuple[str, str]:
    """Format a Diagnostics-specific VQA question and concise answer."""
    fault_map = {
        "faultHyd": "HYD",
        "faultElec": "ELEC",
        "faultRadar": "RADAR",
        "faultFcs": "FCS",
        "faultFuelLow": "FUEL LOW",
        "faultEngHot": "ENG HOT",
    }
    active_faults = [name for key, name in fault_map.items() if state.get(key)]
    fault_text = ", ".join(active_faults) if active_faults else "none"
    q = (
        "<image>Read the diagnostics display: what are the engine RPM, EGT, fuel, "
        "hydraulic pressure, bus voltage, and any active faults?"
    )
    a = (
        f"Engine RPM is {state.get('rpm')}%, EGT is {state.get('egt')}°C, "
        f"fuel is {state.get('fuelLbs')} lbs, hydraulic pressure is {state.get('hydPsi')} PSI, "
        f"and bus voltage is {state.get('busVolts')} V. Active faults: {fault_text}."
    )
    return q, a


VQA_FORMATTERS = {
    "pfd": format_vqa_pfd,
    "nav_hsi": format_vqa_nav_hsi,
    "tactical": format_vqa_tactical,
    "diagnostics": format_vqa_diagnostics,
}


def build_vqa_example(record: dict[str, Any], image_path: str) -> dict[str, Any]:
    """Create a page-specific natural-language VQA ShareGPT example."""
    page = record["page"]
    formatter = VQA_FORMATTERS[page]
    labels = {ann["label"] for ann in record.get("annotations", [])}
    question, answer = formatter(record.get("state", {}), labels)
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        "images": [image_path],
    }


def split_records_stratified(
    records: list[tuple[dict[str, Any], str]],
    val_ratio: float,
    seed: int,
) -> tuple[list[tuple[dict[str, Any], str]], list[tuple[dict[str, Any], str]]]:
    """Split (record, image_path) pairs by page while keeping rare cues represented."""
    rng = random.Random(seed)
    by_page: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for item in records:
        by_page[item[0]["page"]].append(item)

    train_items: list[tuple[dict[str, Any], str]] = []
    val_items: list[tuple[dict[str, Any], str]] = []

    for page, items in sorted(by_page.items()):
        # Ensure rare pull_up_cue samples in pfd are split 1 train / 1 val when present.
        rare = [x for x in items if any(a["label"] == "pull_up_cue" for a in x[0].get("annotations", []))]
        common = [x for x in items if x not in rare]
        rng.shuffle(common)
        rng.shuffle(rare)

        target_val = max(1, round(len(items) * val_ratio))
        if rare:
            val_items.append(rare[0])
            train_items.extend(rare[1:])
            rem_val = max(0, target_val - 1)
        else:
            rem_val = target_val

        val_items.extend(common[:rem_val])
        train_items.extend(common[rem_val:])

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def expand_multitask(items: list[tuple[dict[str, Any], str]], seed: int) -> list[dict[str, Any]]:
    """Expand each (record, image_path) into 3 task examples and shuffle."""
    examples: list[dict[str, Any]] = []
    for record, image_path in items:
        examples.append(build_state_example(record, image_path))
        examples.append(build_grounding_example(record, image_path))
        examples.append(build_vqa_example(record, image_path))
    random.Random(seed).shuffle(examples)
    return examples


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="Root data directory containing batch folders.")
    parser.add_argument("--out-train", default="data/train.jsonl", help="Output training JSONL path.")
    parser.add_argument("--out-val", default="data/val.jsonl", help="Output validation JSONL path.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio per page.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting and shuffling.")
    parser.add_argument(
        "--image-prefix",
        default="",
        help="Optional prefix prepended to relative image paths (e.g. /home/trainer/vlm-finetune).",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifests = sorted(glob.glob(str(data_dir / "*" / "manifest.jsonl")))
    if not manifests:
        raise SystemExit(f"No manifest.jsonl files found under {data_dir}")

    records: list[tuple[dict[str, Any], str]] = []
    for manifest_str in manifests:
        manifest_path = Path(manifest_str)
        batch_dir = manifest_path.parent
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                rel_img = (batch_dir / "images" / f"{rec['sample_id']}.png").as_posix()
                if not Path(rel_img).is_file():
                    raise FileNotFoundError(f"Missing image: {rel_img}")
                img_path = f"{args.image_prefix.rstrip('/')}/{rel_img}" if args.image_prefix else rel_img
                records.append((rec, img_path))

    train_items, val_items = split_records_stratified(records, args.val_ratio, args.seed)
    train_examples = expand_multitask(train_items, args.seed)
    val_examples = expand_multitask(val_items, args.seed + 1)

    write_jsonl(Path(args.out_train), train_examples)
    write_jsonl(Path(args.out_val), val_examples)

    print(
        f"Loaded {len(records)} images from {len(manifests)} batches -> "
        f"{len(train_items)} train images ({len(train_examples)} examples) -> {args.out_train}; "
        f"{len(val_items)} val images ({len(val_examples)} examples) -> {args.out_val}"
    )


if __name__ == "__main__":
    main()
