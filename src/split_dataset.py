from __future__ import annotations

import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Iterable

from project_paths import DATASET_SPLITS_DIR, DOWNLOADED_SEGMENTS_DIR, FILTERED_SEGMENTS_DIR, REPO_ROOT

DEFAULT_CLASS1_MANIFEST = FILTERED_SEGMENTS_DIR / "class_1_manifest.csv"
DEFAULT_CLASS0_MANIFEST = FILTERED_SEGMENTS_DIR / "class_0_manifest.csv"
DEFAULT_AUDIO_ROOT = DOWNLOADED_SEGMENTS_DIR
DEFAULT_OUTPUT_DIR = DATASET_SPLITS_DIR
DEFAULT_SPLIT_ORDER = ("train", "val", "test")
SUPPORTED_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"}
OUTPUT_COLUMNS = [
    "filepath",
    "label",
    "YTID",
    "start_seconds",
    "end_seconds",
    "positive_labels",
]
UNRESOLVED_COLUMNS = [
    "source_manifest",
    "row_number",
    "class_name",
    "label",
    "YTID",
    "start_seconds",
    "end_seconds",
    "positive_labels",
    "reason",
    "reason_detail",
]


@dataclass(frozen=True)
class ManifestRecord:
    source_manifest: Path
    row_number: int
    class_name: str
    label: int
    ytid: str
    start_seconds_text: str
    end_seconds_text: str
    positive_labels: str
    start_seconds: float
    end_seconds: float
    start_millis: int
    end_millis: int

    @property
    def segment_key(self) -> tuple[str, int, int]:
        return (self.ytid, self.start_millis, self.end_millis)

    @property
    def class_segment_key(self) -> tuple[str, str, int, int]:
        return (self.class_name, self.ytid, self.start_millis, self.end_millis)


@dataclass(frozen=True)
class ResolvedRecord:
    manifest: ManifestRecord
    filepath: Path


@dataclass
class GroupBundle:
    ytid: str
    rows: list[ResolvedRecord]
    label_counts: Counter[int]

    @property
    def total_rows(self) -> int:
        return len(self.rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resolve downloaded AudioSet segments and split them into train/val/test CSVs without YTID leakage.",
    )
    parser.add_argument(
        "--class1-manifest",
        type=Path,
        default=DEFAULT_CLASS1_MANIFEST,
        help=f"Path to class_1 manifest CSV. Default: {DEFAULT_CLASS1_MANIFEST}",
    )
    parser.add_argument(
        "--class0-manifest",
        type=Path,
        default=DEFAULT_CLASS0_MANIFEST,
        help=f"Path to class_0 manifest CSV. Default: {DEFAULT_CLASS0_MANIFEST}",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help=(
            "Root directory containing downloaded audio files. "
            "If omitted, the script tries to infer a folder like downloaded_segments/."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory where train.csv / val.csv / test.csv are written. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train split ratio. Default: 0.8",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation split ratio. Set to 0 to disable validation. Default: 0.1",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Test split ratio. Default: 0.1",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=6140,
        help="Deterministic seed used for grouped split assignment. Default: 6140",
    )
    return parser.parse_args()


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> dict[str, float]:
    ratios = {
        "train": train_ratio,
        "val": val_ratio,
        "test": test_ratio,
    }
    for name, value in ratios.items():
        if value < 0:
            raise ValueError(f"{name}_ratio must be non-negative, got {value}")

    if train_ratio <= 0:
        raise ValueError(f"train_ratio must be > 0, got {train_ratio}")
    if test_ratio <= 0:
        raise ValueError(f"test_ratio must be > 0, got {test_ratio}")

    total = sum(ratios.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            "train_ratio + val_ratio + test_ratio must sum to 1.0, "
            f"got {train_ratio} + {val_ratio} + {test_ratio} = {total}"
        )
    return ratios


def require_file(path: Path, description: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{description} not found: {resolved}")
    return resolved


def infer_audio_root(explicit_audio_root: Path | None) -> Path:
    if explicit_audio_root is not None:
        resolved = explicit_audio_root.expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"audio_root does not exist: {resolved}")
        if not resolved.is_dir():
            raise NotADirectoryError(f"audio_root is not a directory: {resolved}")
        return resolved

    direct_candidate = DEFAULT_AUDIO_ROOT.resolve()
    if direct_candidate.is_dir():
        return direct_candidate

    for child in sorted(REPO_ROOT.iterdir()):
        if not child.is_dir():
            continue
        if (child / "class_1").is_dir() and (child / "class_0").is_dir():
            return child.resolve()

    raise FileNotFoundError(
        "Could not infer audio_root. Pass --audio-root explicitly; expected a directory like "
        f"{DEFAULT_AUDIO_ROOT}"
    )


def parse_seconds(raw_value: str, *, manifest_path: Path, row_number: int, field_name: str) -> tuple[str, float, int]:
    text = raw_value.strip()
    if not text:
        raise ValueError(f"{manifest_path}:{row_number} is missing {field_name}")

    try:
        decimal_value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"{manifest_path}:{row_number} has invalid {field_name}: {text!r}") from exc

    if decimal_value < 0:
        raise ValueError(f"{manifest_path}:{row_number} has negative {field_name}: {text!r}")

    millis = int((decimal_value * Decimal("1000")).to_integral_value(rounding=ROUND_HALF_UP))
    return text, float(decimal_value), millis


def load_manifest(manifest_path: Path, *, label: int, class_name: str) -> list[ManifestRecord]:
    rows: list[ManifestRecord] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required_fields = {"YTID", "start_seconds", "end_seconds", "positive_labels"}
        missing_fields = required_fields.difference(reader.fieldnames or [])
        if missing_fields:
            missing_text = ", ".join(sorted(missing_fields))
            raise ValueError(f"{manifest_path} is missing required columns: {missing_text}")

        for row_number, row in enumerate(reader, start=2):
            ytid = (row.get("YTID") or "").strip()
            if not ytid:
                raise ValueError(f"{manifest_path}:{row_number} is missing YTID")

            start_text, start_seconds, start_millis = parse_seconds(
                row.get("start_seconds") or "",
                manifest_path=manifest_path,
                row_number=row_number,
                field_name="start_seconds",
            )
            end_text, end_seconds, end_millis = parse_seconds(
                row.get("end_seconds") or "",
                manifest_path=manifest_path,
                row_number=row_number,
                field_name="end_seconds",
            )
            if end_seconds <= start_seconds:
                raise ValueError(
                    f"{manifest_path}:{row_number} has non-positive duration: "
                    f"{start_seconds} -> {end_seconds}"
                )

            rows.append(
                ManifestRecord(
                    source_manifest=manifest_path,
                    row_number=row_number,
                    class_name=class_name,
                    label=label,
                    ytid=ytid,
                    start_seconds_text=start_text,
                    end_seconds_text=end_text,
                    positive_labels=(row.get("positive_labels") or "").strip(),
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    start_millis=start_millis,
                    end_millis=end_millis,
                )
            )
    return rows


def format_millis(millis: int) -> str:
    return f"{millis:09d}"


def segment_filename(record: ManifestRecord, suffix: str = ".wav") -> str:
    return (
        f"{record.ytid}_{format_millis(record.start_millis)}_{format_millis(record.end_millis)}{suffix}"
    )


def parse_segment_filename(path: Path) -> tuple[str, int, int] | None:
    stem = path.stem
    parts = stem.rsplit("_", 2)
    if len(parts) != 3:
        return None

    ytid, start_text, end_text = parts
    if not ytid or not start_text.isdigit() or not end_text.isdigit():
        return None
    return (ytid, int(start_text), int(end_text))


def append_unique(paths: list[Path], candidate: Path) -> None:
    resolved = candidate.resolve()
    if resolved not in paths:
        paths.append(resolved)


def build_audio_index(audio_root: Path) -> tuple[dict[tuple[str, int, int], list[Path]], dict[tuple[str, str, int, int], list[Path]]]:
    segment_index: dict[tuple[str, int, int], list[Path]] = defaultdict(list)
    class_segment_index: dict[tuple[str, str, int, int], list[Path]] = defaultdict(list)

    for path in sorted(audio_root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_AUDIO_SUFFIXES:
            continue

        parsed = parse_segment_filename(path)
        if parsed is None:
            continue

        ytid, start_millis, end_millis = parsed
        append_unique(segment_index[(ytid, start_millis, end_millis)], path)
        append_unique(class_segment_index[(path.parent.name, ytid, start_millis, end_millis)], path)

    return dict(segment_index), dict(class_segment_index)


def load_summary_index(audio_root: Path) -> dict[tuple[str, str, int, int], list[Path]]:
    summary_index: dict[tuple[str, str, int, int], list[Path]] = defaultdict(list)
    candidate_paths: list[Path] = []
    for path in [audio_root / "download_summary.csv", DEFAULT_AUDIO_ROOT / "download_summary.csv"]:
        resolved = path.resolve()
        if resolved.is_file() and resolved not in candidate_paths:
            candidate_paths.append(resolved)

    for summary_path in candidate_paths:
        with summary_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                class_name = (row.get("class_name") or "").strip()
                ytid = (row.get("YTID") or "").strip()
                if not class_name or not ytid:
                    continue

                try:
                    _, _, start_millis = parse_seconds(
                        row.get("start_seconds") or "",
                        manifest_path=summary_path,
                        row_number=0,
                        field_name="start_seconds",
                    )
                    _, _, end_millis = parse_seconds(
                        row.get("end_seconds") or "",
                        manifest_path=summary_path,
                        row_number=0,
                        field_name="end_seconds",
                    )
                except ValueError:
                    continue

                output_path_text = (row.get("output_path") or "").strip()
                if not output_path_text:
                    continue

                output_path = Path(output_path_text)
                candidates = [
                    output_path,
                    audio_root / class_name / output_path.name,
                ]
                for candidate in candidates:
                    if candidate.is_file():
                        append_unique(
                            summary_index[(class_name, ytid, start_millis, end_millis)],
                            candidate,
                        )

    return dict(summary_index)


def resolve_record(
    record: ManifestRecord,
    *,
    audio_root: Path,
    segment_index: dict[tuple[str, int, int], list[Path]],
    class_segment_index: dict[tuple[str, str, int, int], list[Path]],
    summary_index: dict[tuple[str, str, int, int], list[Path]],
) -> tuple[Path | None, str | None, str | None]:
    ordered_candidates: list[Path] = []

    for suffix in sorted(SUPPORTED_AUDIO_SUFFIXES):
        expected = audio_root / record.class_name / segment_filename(record, suffix=suffix)
        if expected.is_file():
            append_unique(ordered_candidates, expected)

    for candidate in summary_index.get(record.class_segment_key, []):
        if candidate.is_file():
            append_unique(ordered_candidates, candidate)

    for candidate in class_segment_index.get(record.class_segment_key, []):
        if candidate.is_file():
            append_unique(ordered_candidates, candidate)

    for candidate in segment_index.get(record.segment_key, []):
        if candidate.is_file():
            append_unique(ordered_candidates, candidate)

    if not ordered_candidates:
        missing_name = segment_filename(record)
        return None, "missing_local_audio", f"expected something like {record.class_name}/{missing_name}"

    class_matches = [path for path in ordered_candidates if path.parent.name == record.class_name]
    if len(class_matches) == 1:
        return class_matches[0], None, None
    if len(ordered_candidates) == 1:
        return ordered_candidates[0], None, None

    candidate_text = "; ".join(str(path) for path in ordered_candidates[:5])
    return None, "ambiguous_multiple_matches", candidate_text


def resolve_records(
    manifest_rows: Iterable[ManifestRecord],
    *,
    audio_root: Path,
    segment_index: dict[tuple[str, int, int], list[Path]],
    class_segment_index: dict[tuple[str, str, int, int], list[Path]],
    summary_index: dict[tuple[str, str, int, int], list[Path]],
) -> tuple[list[ResolvedRecord], list[dict[str, str]]]:
    resolved: list[ResolvedRecord] = []
    unresolved: list[dict[str, str]] = []

    for record in manifest_rows:
        filepath, reason, reason_detail = resolve_record(
            record,
            audio_root=audio_root,
            segment_index=segment_index,
            class_segment_index=class_segment_index,
            summary_index=summary_index,
        )
        if filepath is None:
            unresolved.append(
                {
                    "source_manifest": str(record.source_manifest),
                    "row_number": str(record.row_number),
                    "class_name": record.class_name,
                    "label": str(record.label),
                    "YTID": record.ytid,
                    "start_seconds": record.start_seconds_text,
                    "end_seconds": record.end_seconds_text,
                    "positive_labels": record.positive_labels,
                    "reason": reason or "unresolved",
                    "reason_detail": reason_detail or "",
                }
            )
            continue

        resolved.append(ResolvedRecord(manifest=record, filepath=filepath.resolve()))

    return resolved, unresolved


def build_groups(rows: Iterable[ResolvedRecord]) -> list[GroupBundle]:
    grouped_rows: dict[str, list[ResolvedRecord]] = defaultdict(list)
    for row in rows:
        grouped_rows[row.manifest.ytid].append(row)

    bundles: list[GroupBundle] = []
    for ytid, group_rows in grouped_rows.items():
        label_counts = Counter(item.manifest.label for item in group_rows)
        bundles.append(GroupBundle(ytid=ytid, rows=group_rows, label_counts=label_counts))
    return bundles


def assignment_cost(
    split_totals: dict[str, int],
    split_label_counts: dict[str, Counter[int]],
    target_totals: dict[str, float],
    target_label_counts: dict[str, dict[int, float]],
    active_splits: list[str],
) -> float:
    cost = 0.0
    for split_name in active_splits:
        target_total = max(target_totals[split_name], 1.0)
        actual_total = split_totals[split_name]
        total_delta = actual_total - target_totals[split_name]
        cost += abs(total_delta) / target_total
        if total_delta > 0:
            cost += 0.35 * (total_delta / target_total)

        for label in (0, 1):
            target_label = max(target_label_counts[split_name][label], 1.0)
            actual_label = split_label_counts[split_name][label]
            label_delta = actual_label - target_label_counts[split_name][label]
            cost += 1.75 * abs(label_delta) / target_label
            if label_delta > 0:
                cost += 0.5 * (label_delta / target_label)
    return cost


def split_grouped_stratified(rows: list[ResolvedRecord], ratios: dict[str, float], seed: int) -> dict[str, list[ResolvedRecord]]:
    active_splits = [name for name in DEFAULT_SPLIT_ORDER if ratios[name] > 0]
    if not active_splits:
        raise ValueError("At least one split must have a positive ratio")

    all_groups = build_groups(rows)
    rng = random.Random(seed)
    rng.shuffle(all_groups)
    all_groups.sort(
        key=lambda group: (
            -group.total_rows,
            -abs(group.label_counts.get(1, 0) - group.label_counts.get(0, 0)),
        )
    )

    total_rows = len(rows)
    total_label_counts = Counter(item.manifest.label for item in rows)
    target_totals = {split_name: total_rows * ratios[split_name] for split_name in DEFAULT_SPLIT_ORDER}
    target_label_counts = {
        split_name: {
            0: total_label_counts[0] * ratios[split_name],
            1: total_label_counts[1] * ratios[split_name],
        }
        for split_name in DEFAULT_SPLIT_ORDER
    }

    split_totals = {split_name: 0 for split_name in DEFAULT_SPLIT_ORDER}
    split_label_counts = {split_name: Counter() for split_name in DEFAULT_SPLIT_ORDER}
    assignments: dict[str, list[ResolvedRecord]] = {split_name: [] for split_name in DEFAULT_SPLIT_ORDER}

    for group in all_groups:
        best_split: str | None = None
        best_score: tuple[float, float, int] | None = None

        for split_name in active_splits:
            split_totals[split_name] += group.total_rows
            split_label_counts[split_name].update(group.label_counts)

            cost = assignment_cost(
                split_totals,
                split_label_counts,
                target_totals,
                target_label_counts,
                active_splits,
            )
            total_gap = abs(split_totals[split_name] - target_totals[split_name])
            split_priority = DEFAULT_SPLIT_ORDER.index(split_name)
            score = (cost, total_gap, split_priority)

            split_totals[split_name] -= group.total_rows
            split_label_counts[split_name].subtract(group.label_counts)
            split_label_counts[split_name] += Counter()

            if best_score is None or score < best_score:
                best_score = score
                best_split = split_name

        if best_split is None:
            raise RuntimeError(f"Failed to assign YTID group {group.ytid}")

        assignments[best_split].extend(group.rows)
        split_totals[best_split] += group.total_rows
        split_label_counts[best_split].update(group.label_counts)

    for split_name in assignments:
        assignments[split_name].sort(
            key=lambda row: (
                row.manifest.label,
                row.manifest.ytid,
                row.manifest.start_millis,
                row.manifest.end_millis,
            )
        )

    return assignments


def ensure_no_ytid_overlap(assignments: dict[str, list[ResolvedRecord]]) -> None:
    split_to_ytids = {
        split_name: {row.manifest.ytid for row in rows}
        for split_name, rows in assignments.items()
    }

    checked_pairs = [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ]
    for left_name, right_name in checked_pairs:
        overlap = split_to_ytids[left_name].intersection(split_to_ytids[right_name])
        if overlap:
            sample = ", ".join(sorted(list(overlap))[:5])
            raise RuntimeError(
                f"YTID leakage detected between {left_name} and {right_name}: "
                f"{len(overlap)} overlapping IDs, e.g. {sample}"
            )


def write_split_csv(path: Path, rows: Iterable[ResolvedRecord]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "filepath": str(row.filepath),
                    "label": row.manifest.label,
                    "YTID": row.manifest.ytid,
                    "start_seconds": row.manifest.start_seconds_text,
                    "end_seconds": row.manifest.end_seconds_text,
                    "positive_labels": row.manifest.positive_labels,
                }
            )


def write_unresolved_csv(path: Path, rows: Iterable[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=UNRESOLVED_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def describe_counts(rows: Iterable[ResolvedRecord]) -> tuple[int, int, int, int]:
    rows_list = list(rows)
    label_counts = Counter(row.manifest.label for row in rows_list)
    ytid_count = len({row.manifest.ytid for row in rows_list})
    return len(rows_list), label_counts[1], label_counts[0], ytid_count


def format_ratio(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0.00%"
    return f"{(100.0 * numerator / denominator):.2f}%"


def print_summary(
    *,
    audio_root: Path,
    output_dir: Path,
    input_rows: list[ManifestRecord],
    resolved_rows: list[ResolvedRecord],
    unresolved_rows: list[dict[str, str]],
    assignments: dict[str, list[ResolvedRecord]],
    ratios: dict[str, float],
) -> None:
    input_label_counts = Counter(row.label for row in input_rows)
    resolved_label_counts = Counter(row.manifest.label for row in resolved_rows)
    unresolved_label_counts = Counter(int(row["label"]) for row in unresolved_rows)
    unresolved_reason_counts = Counter(row["reason"] for row in unresolved_rows)

    print(f"Audio root: {audio_root}")
    print(f"Output dir: {output_dir}")
    print()
    print("Input manifest rows:")
    print(
        f"  class_1: {input_label_counts[1]} rows | "
        f"class_0: {input_label_counts[0]} rows | total: {len(input_rows)}"
    )
    print("Resolved local files:")
    print(
        f"  class_1: {resolved_label_counts[1]} | "
        f"class_0: {resolved_label_counts[0]} | total: {len(resolved_rows)}"
    )
    print("Unresolved / skipped rows:")
    print(
        f"  class_1: {unresolved_label_counts[1]} | "
        f"class_0: {unresolved_label_counts[0]} | total: {len(unresolved_rows)}"
    )
    if unresolved_reason_counts:
        print("  reasons:")
        for reason, count in unresolved_reason_counts.most_common():
            print(f"    {reason}: {count}")
    print()
    print("Split summary:")
    for split_name in DEFAULT_SPLIT_ORDER:
        rows = assignments[split_name]
        total_rows, class1_count, class0_count, ytid_count = describe_counts(rows)
        requested_ratio = ratios[split_name]
        print(
            f"  {split_name}: rows={total_rows} | ytid_groups={ytid_count} | "
            f"class_1={class1_count} ({format_ratio(class1_count, total_rows)}) | "
            f"class_0={class0_count} ({format_ratio(class0_count, total_rows)}) | "
            f"target_ratio={requested_ratio:.3f}"
        )
    print()
    print("Leakage check:")
    print("  PASS: no YTID overlaps across train / val / test")


def main() -> int:
    args = parse_args()
    ratios = validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    class1_manifest = require_file(args.class1_manifest, "class1 manifest")
    class0_manifest = require_file(args.class0_manifest, "class0 manifest")
    audio_root = infer_audio_root(args.audio_root)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    class1_rows = load_manifest(class1_manifest, label=1, class_name="class_1")
    class0_rows = load_manifest(class0_manifest, label=0, class_name="class_0")
    manifest_rows = class1_rows + class0_rows

    segment_index, class_segment_index = build_audio_index(audio_root)
    if not segment_index:
        raise FileNotFoundError(
            f"No audio segment files found under {audio_root}. "
            f"Expected filenames like YTID_000030000_000040000.wav"
        )
    summary_index = load_summary_index(audio_root)

    resolved_rows, unresolved_rows = resolve_records(
        manifest_rows,
        audio_root=audio_root,
        segment_index=segment_index,
        class_segment_index=class_segment_index,
        summary_index=summary_index,
    )
    if not resolved_rows:
        raise RuntimeError("No manifest rows could be resolved to local audio files")

    assignments = split_grouped_stratified(resolved_rows, ratios, args.seed)
    ensure_no_ytid_overlap(assignments)

    write_split_csv(output_dir / "train.csv", assignments["train"])
    write_split_csv(output_dir / "val.csv", assignments["val"])
    write_split_csv(output_dir / "test.csv", assignments["test"])
    write_unresolved_csv(output_dir / "unresolved_rows.csv", unresolved_rows)

    print_summary(
        audio_root=audio_root,
        output_dir=output_dir,
        input_rows=manifest_rows,
        resolved_rows=resolved_rows,
        unresolved_rows=unresolved_rows,
        assignments=assignments,
        ratios=ratios,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Example:
# python src/split_dataset.py --output-dir data/dataset_splits --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --seed 6140
