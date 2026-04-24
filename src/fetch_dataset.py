from __future__ import annotations

import argparse
import csv
import json
import random

from project_paths import FILTERED_SEGMENTS_DIR, ONTOLOGY_JSON, RAW_AUDIOSET_CSV

# Positive class roots broaden class 1 toward natural speech variants.
CLASS_1_ROOTS = {
    "/m/09x0r",    # Speech
    "/m/02rtxlg",  # Whispering
}
# These strata reserve quota so class 1 is not dominated by plain speech.
CLASS_1_STRATA_WEIGHTS = {
    "/m/02rtxlg": 0.125,  # Whispering
    "/m/01h8n0": 0.125,   # Conversation
    "/m/02qldy": 0.125,   # Narration, monologue
    "/m/05zppz": 0.10,    # Male speech, man speaking
    "/m/02zsn": 0.10,     # Female speech, woman speaking
    "/m/0ytgt": 0.10,     # Child speech, kid speaking
    "/m/0261r1": 0.05,    # Babbling
}
CLASS_1_FALLBACK_LABEL = "/m/09x0r"  # Generic speech fills the remaining quota.
CLASS_1_EXCLUDE = {
    "/m/0brhx",  # Speech synthesizer
}

# Negative class strata reserve quota across knocks, friction, and ambient noise.
CLASS_0_STRATA_WEIGHTS = {
    "/m/0316dw": 0.125,   # Typing
    "/m/07r4wb8": 0.05,   # Knock
    "/m/07qcpgn": 0.125,  # Tap
    "/m/07qb_dv": 0.05,   # Scratch
    "/m/07qv4k0": 0.05,   # Scrape
    "/m/07pdjhy": 0.10,   # Rub
    "/m/09t49": 0.10,     # Rustling leaves
    "/t/dd00092": 0.125,  # Wind noise (microphone)
    "/m/06mb1": 0.125,    # Rain
    "/m/0chx_": 0.15,     # White noise
}
CLASS_0_TARGETS = set(CLASS_0_STRATA_WEIGHTS)

DEFAULT_SAMPLES_PER_CLASS = 2000
DEFAULT_RANDOM_SEED = 6140
OVERFLOW_SAMPLE_SIZE_MULTIPLIER = 2

SOURCE_CSV = RAW_AUDIOSET_CSV
ONTOLOGY_PATH = ONTOLOGY_JSON
OUTPUT_DIR = FILTERED_SEGMENTS_DIR
CLASS_1_OUTPUT = OUTPUT_DIR / "class_1_manifest.csv"
CLASS_0_OUTPUT = OUTPUT_DIR / "class_0_manifest.csv"
FIELDNAMES = ["YTID", "start_seconds", "end_seconds", "positive_labels"]
HUMAN_VOICE_ROOT = "/m/09l8g"


class ReservoirSampler:
    def __init__(self, target_size: int, seed: str):
        self.target_size = target_size
        self.seed = seed
        self.rng = random.Random(seed)
        self.rows: list[dict[str, str]] = []
        self.seen = 0

    def consider(self, row: dict[str, str]) -> None:
        if self.target_size <= 0:
            return

        self.seen += 1
        if len(self.rows) < self.target_size:
            self.rows.append(row)
            return

        replace_index = self.rng.randrange(self.seen)
        if replace_index < self.target_size:
            self.rows[replace_index] = row

    def shuffled_rows(self) -> list[dict[str, str]]:
        rows = list(self.rows)
        random.Random(f"{self.seed}:order").shuffle(rows)
        return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build balanced AudioSet manifests.")
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=DEFAULT_SAMPLES_PER_CLASS,
        help="Number of rows to export for each class.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Deterministic random seed for reservoir sampling.",
    )
    return parser.parse_args()


def iter_dataset_rows(csv_path: Path):
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        dataset_lines = (line for line in handle if not line.startswith("#"))
        reader = csv.DictReader(dataset_lines, fieldnames=FIELDNAMES, skipinitialspace=True)
        for row in reader:
            row["positive_labels"] = row["positive_labels"].strip().strip('"')
            yield row


def parse_labels(label_text: str) -> set[str]:
    return {label.strip() for label in label_text.split(",") if label.strip()}


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def load_ontology_index(path: Path) -> dict[str, dict]:
    with path.open("r", encoding="utf-8") as handle:
        return {item["id"]: item for item in json.load(handle)}


def collect_descendants(root_id: str, ontology_index: dict[str, dict]) -> set[str]:
    descendants: set[str] = set()
    stack = [root_id]

    while stack:
        current = stack.pop()
        if current in descendants:
            continue

        descendants.add(current)
        stack.extend(ontology_index.get(current, {}).get("child_ids", []))

    return descendants


def allocate_targets(
    sample_count: int,
    weights: dict[str, float],
    *,
    allow_fallback: bool,
) -> tuple[dict[str, int], int]:
    total_weight = sum(weights.values())
    if total_weight > 1.0 + 1e-9:
        raise ValueError("Stratum weights exceed 1.0")
    if not allow_fallback and abs(total_weight - 1.0) > 1e-9:
        raise ValueError("Non-fallback strata must sum to 1.0")

    exact_targets = {label_id: sample_count * weight for label_id, weight in weights.items()}
    targets = {label_id: int(target) for label_id, target in exact_targets.items()}
    remainder = sample_count - sum(targets.values())

    if allow_fallback:
        return targets, remainder

    fractional_parts = sorted(
        (
            exact_targets[label_id] - targets[label_id],
            -index,
            label_id,
        )
        for index, label_id in enumerate(weights)
    )
    for _, _, label_id in fractional_parts[:remainder]:
        targets[label_id] += 1

    return targets, 0


def row_key(row: dict[str, str]) -> tuple[str, str, str]:
    return (row["YTID"], row["start_seconds"], row["end_seconds"])


def select_bucket(
    labels: set[str],
    *,
    candidate_labels: set[str],
    priority_labels: tuple[str, ...],
    fallback_label: str | None = None,
) -> str | None:
    if not labels & candidate_labels:
        return None

    for label_id in priority_labels:
        if label_id in labels:
            return label_id

    return fallback_label


def interleave_rows(row_groups: list[list[dict[str, str]]]) -> list[dict[str, str]]:
    merged_rows: list[dict[str, str]] = []
    max_group_size = max((len(rows) for rows in row_groups), default=0)

    for row_index in range(max_group_size):
        for rows in row_groups:
            if row_index < len(rows):
                merged_rows.append(rows[row_index])

    return merged_rows


def process_sample(
    row: dict[str, str],
    bucket: str | None,
    *,
    bucket_samplers: dict[str, ReservoirSampler],
    fallback_sampler: ReservoirSampler | None,
    overflow_sampler: ReservoirSampler,
) -> None:
    if bucket is None:
        return

    overflow_sampler.consider(row)
    if bucket in bucket_samplers:
        bucket_samplers[bucket].consider(row)
    elif fallback_sampler is not None:
        fallback_sampler.consider(row)


def assemble_manifest(
    *,
    priority_labels: tuple[str, ...],
    bucket_samplers: dict[str, ReservoirSampler],
    fallback_sampler: ReservoirSampler | None,
    overflow_sampler: ReservoirSampler,
    sample_count: int,
) -> list[dict[str, str]]:
    row_groups = [bucket_samplers[label_id].shuffled_rows() for label_id in priority_labels]
    if fallback_sampler is not None:
        row_groups.append(fallback_sampler.shuffled_rows())

    rows = interleave_rows(row_groups)
    if len(rows) >= sample_count:
        return rows[:sample_count]

    seen_keys = {row_key(row) for row in rows}
    for row in overflow_sampler.shuffled_rows():
        key = row_key(row)
        if key in seen_keys:
            continue

        rows.append(row)
        seen_keys.add(key)
        if len(rows) >= sample_count:
            break

    return rows


def main() -> None:
    args = parse_args()
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {SOURCE_CSV}")
    if not ONTOLOGY_PATH.exists():
        raise FileNotFoundError(f"Ontology JSON not found: {ONTOLOGY_PATH}")

    ontology_index = load_ontology_index(ONTOLOGY_PATH)
    class_1_labels = set()
    for root_id in CLASS_1_ROOTS:
        class_1_labels.update(collect_descendants(root_id, ontology_index))
    class_1_labels.difference_update(CLASS_1_EXCLUDE)
    human_voice_labels = collect_descendants(HUMAN_VOICE_ROOT, ontology_index)

    class_1_priority = tuple(CLASS_1_STRATA_WEIGHTS)
    class_0_priority = tuple(CLASS_0_STRATA_WEIGHTS)

    class_1_targets, class_1_fallback_target = allocate_targets(
        args.samples_per_class,
        CLASS_1_STRATA_WEIGHTS,
        allow_fallback=True,
    )
    class_0_targets, class_0_fallback_target = allocate_targets(
        args.samples_per_class,
        CLASS_0_STRATA_WEIGHTS,
        allow_fallback=False,
    )

    class_1_samplers = {
        label_id: ReservoirSampler(target_size, f"{args.seed}:class1:{label_id}")
        for label_id, target_size in class_1_targets.items()
    }
    class_0_samplers = {
        label_id: ReservoirSampler(target_size, f"{args.seed}:class0:{label_id}")
        for label_id, target_size in class_0_targets.items()
    }

    class_1_fallback_sampler = ReservoirSampler(
        class_1_fallback_target,
        f"{args.seed}:class1:fallback",
    )
    class_0_fallback_sampler = (
        ReservoirSampler(class_0_fallback_target, f"{args.seed}:class0:fallback")
        if class_0_fallback_target > 0
        else None
    )

    overflow_target = args.samples_per_class * OVERFLOW_SAMPLE_SIZE_MULTIPLIER
    class_1_overflow_sampler = ReservoirSampler(overflow_target, f"{args.seed}:class1:overflow")
    class_0_overflow_sampler = ReservoirSampler(overflow_target, f"{args.seed}:class0:overflow")

    for row in iter_dataset_rows(SOURCE_CSV):
        labels = parse_labels(row["positive_labels"])

        class_1_bucket = None
        if not labels & CLASS_1_EXCLUDE:
            class_1_bucket = select_bucket(
                labels,
                candidate_labels=class_1_labels,
                priority_labels=class_1_priority,
                fallback_label=CLASS_1_FALLBACK_LABEL,
            )

        class_0_bucket = None
        if not labels & human_voice_labels:
            class_0_bucket = select_bucket(
                labels,
                candidate_labels=CLASS_0_TARGETS,
                priority_labels=class_0_priority,
            )

        process_sample(
            row,
            class_1_bucket,
            bucket_samplers=class_1_samplers,
            fallback_sampler=class_1_fallback_sampler,
            overflow_sampler=class_1_overflow_sampler,
        )
        process_sample(
            row,
            class_0_bucket,
            bucket_samplers=class_0_samplers,
            fallback_sampler=class_0_fallback_sampler,
            overflow_sampler=class_0_overflow_sampler,
        )

    class_1_rows = assemble_manifest(
        priority_labels=class_1_priority,
        bucket_samplers=class_1_samplers,
        fallback_sampler=class_1_fallback_sampler,
        overflow_sampler=class_1_overflow_sampler,
        sample_count=args.samples_per_class,
    )
    class_0_rows = assemble_manifest(
        priority_labels=class_0_priority,
        bucket_samplers=class_0_samplers,
        fallback_sampler=class_0_fallback_sampler,
        overflow_sampler=class_0_overflow_sampler,
        sample_count=args.samples_per_class,
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    write_manifest(CLASS_1_OUTPUT, class_1_rows)
    write_manifest(CLASS_0_OUTPUT, class_0_rows)

    print(f"seed: {args.seed}")
    print(f"class_1 samples: {len(class_1_rows)} -> {CLASS_1_OUTPUT}")
    print(f"class_0 samples: {len(class_0_rows)} -> {CLASS_0_OUTPUT}")


if __name__ == "__main__":
    main()
