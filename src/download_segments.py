from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from project_paths import (
    FILTERED_SEGMENTS_DIR,
    REPO_ROOT,
    DOWNLOADED_SEGMENTS_DIR,
    YOUTUBE_AUDIO_CACHE_DIR,
)

DEFAULT_MANIFESTS = [
    FILTERED_SEGMENTS_DIR / "class_1_manifest.csv",
    FILTERED_SEGMENTS_DIR / "class_0_manifest.csv",
]
DEFAULT_OUTPUT_DIR = DOWNLOADED_SEGMENTS_DIR
DEFAULT_CACHE_DIR = YOUTUBE_AUDIO_CACHE_DIR
DEFAULT_SUMMARY_PATH = DEFAULT_OUTPUT_DIR / "download_summary.csv"
DEFAULT_ERROR_LOG = DEFAULT_OUTPUT_DIR / "download_errors.csv"
DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_CHANNELS = 1
DEFAULT_DOWNLOAD_RETRIES = 3
@dataclass(frozen=True)
class SegmentRequest:
    source_manifest: Path
    class_name: str
    ytid: str
    start_seconds: float
    end_seconds: float
    positive_labels: str
    output_path: Path

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download YouTube audio for AudioSet manifests and extract labeled segments.",
    )
    parser.add_argument(
        "manifests",
        nargs="*",
        type=Path,
        help="Manifest CSV files produced by fetch_dataset.py. Defaults to both class manifests.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory where class folders and trimmed WAV files are written. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Directory for cached source audio downloads. Default: {DEFAULT_CACHE_DIR}",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help=f"CSV file recording successful segment exports. Default: {DEFAULT_SUMMARY_PATH}",
    )
    parser.add_argument(
        "--error-log",
        type=Path,
        default=DEFAULT_ERROR_LOG,
        help=f"CSV file recording failed downloads or trims. Default: {DEFAULT_ERROR_LOG}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N manifest rows after deduplication.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recreate segment WAV files even if they already exist.",
    )
    parser.add_argument(
        "--cleanup-cache",
        action="store_true",
        help="Delete cached source audio after each video's segments are extracted.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse manifests and print what would be downloaded without running yt-dlp or ffmpeg.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help=f"Output WAV sample rate. Default: {DEFAULT_SAMPLE_RATE}",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=DEFAULT_CHANNELS,
        help=f"Output WAV channel count. Default: {DEFAULT_CHANNELS}",
    )
    parser.add_argument(
        "--download-retries",
        type=int,
        default=DEFAULT_DOWNLOAD_RETRIES,
        help=f"Retry count passed to yt-dlp. Default: {DEFAULT_DOWNLOAD_RETRIES}",
    )
    parser.add_argument(
        "--yt-dlp-bin",
        default=None,
        help="Path to yt-dlp executable. Defaults to ./.venv/bin/yt-dlp when available, else PATH lookup.",
    )
    parser.add_argument(
        "--ffmpeg-bin",
        default=None,
        help="Path to ffmpeg executable. Defaults to PATH lookup, then imageio-ffmpeg if installed.",
    )
    parser.add_argument(
        "--cookies",
        type=Path,
        default=None,
        help="Optional Netscape-format cookies file for yt-dlp.",
    )
    parser.add_argument(
        "--cookies-from-browser",
        default=None,
        help="Optional browser name for yt-dlp cookie extraction, e.g. chrome or safari.",
    )
    return parser.parse_args()


def default_manifests() -> list[Path]:
    return [path for path in DEFAULT_MANIFESTS if path.exists()]


def resolve_manifests(manifests: list[Path]) -> list[Path]:
    resolved = [path.resolve() for path in (manifests or default_manifests())]
    if not resolved:
        raise FileNotFoundError(
            "No manifest files were provided and default manifests were not found under data/filtered_segments/."
        )
    missing = [path for path in resolved if not path.exists()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Manifest files not found: {missing_text}")
    return resolved


def infer_class_name(manifest_path: Path) -> str:
    stem = manifest_path.stem
    if stem.endswith("_manifest"):
        return stem[: -len("_manifest")]
    return stem


def format_millis(seconds: float) -> str:
    return f"{int(round(seconds * 1000)):09d}"


def segment_output_path(output_dir: Path, class_name: str, ytid: str, start_seconds: float, end_seconds: float) -> Path:
    filename = f"{ytid}_{format_millis(start_seconds)}_{format_millis(end_seconds)}.wav"
    return output_dir / class_name / filename


def load_segment_requests(manifests: list[Path], output_dir: Path, limit: int | None) -> list[SegmentRequest]:
    requests: list[SegmentRequest] = []
    seen_keys: set[tuple[str, str, float, float]] = set()

    for manifest_path in manifests:
        class_name = infer_class_name(manifest_path)
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row_number, row in enumerate(reader, start=2):
                ytid = (row.get("YTID") or "").strip()
                start_text = (row.get("start_seconds") or "").strip()
                end_text = (row.get("end_seconds") or "").strip()
                labels = (row.get("positive_labels") or "").strip()

                if not ytid:
                    raise ValueError(f"{manifest_path}:{row_number} is missing YTID")

                try:
                    start_seconds = float(start_text)
                    end_seconds = float(end_text)
                except ValueError as exc:
                    raise ValueError(
                        f"{manifest_path}:{row_number} has invalid segment bounds: "
                        f"start_seconds={start_text!r}, end_seconds={end_text!r}"
                    ) from exc

                if end_seconds <= start_seconds:
                    raise ValueError(
                        f"{manifest_path}:{row_number} has non-positive duration: "
                        f"{start_seconds} -> {end_seconds}"
                    )

                dedupe_key = (class_name, ytid, start_seconds, end_seconds)
                if dedupe_key in seen_keys:
                    continue
                seen_keys.add(dedupe_key)

                requests.append(
                    SegmentRequest(
                        source_manifest=manifest_path,
                        class_name=class_name,
                        ytid=ytid,
                        start_seconds=start_seconds,
                        end_seconds=end_seconds,
                        positive_labels=labels,
                        output_path=segment_output_path(output_dir, class_name, ytid, start_seconds, end_seconds),
                    )
                )
                if limit is not None and len(requests) >= limit:
                    return requests

    return requests


def group_by_video(requests: list[SegmentRequest]) -> OrderedDict[str, list[SegmentRequest]]:
    grouped: OrderedDict[str, list[SegmentRequest]] = OrderedDict()
    for request in requests:
        grouped.setdefault(request.ytid, []).append(request)
    return grouped


def resolve_binary(explicit_value: str | None, local_candidates: list[Path], path_candidates: list[str], name: str) -> str:
    if explicit_value:
        return explicit_value

    for candidate in local_candidates:
        if candidate.exists():
            return str(candidate)

    for candidate in path_candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved

    raise FileNotFoundError(f"Could not find {name}. Install it or pass --{name}-bin explicitly.")


def resolve_ffmpeg_binary(explicit_value: str | None) -> str:
    try:
        return resolve_binary(explicit_value, [], ["ffmpeg"], "ffmpeg")
    except FileNotFoundError as exc:
        if explicit_value:
            raise

        try:
            import imageio_ffmpeg
        except Exception:  # noqa: BLE001
            raise exc

        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        if ffmpeg_path and Path(ffmpeg_path).exists():
            return ffmpeg_path
        raise exc


def run_command(command: list[str]) -> str:
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=True,
    )
    return completed.stdout.strip()


def format_command_error(exc: subprocess.CalledProcessError) -> str:
    output_parts = [part.strip() for part in [exc.stdout, exc.stderr] if part and part.strip()]
    if output_parts:
        return "\n".join(output_parts)
    return str(exc)


def find_cached_audio(cache_dir: Path, ytid: str) -> Path | None:
    if not cache_dir.exists():
        return None

    ignored_suffixes = {".part", ".ytdl", ".temp"}
    matches = [
        path
        for path in cache_dir.glob(f"{ytid}.*")
        if path.is_file() and path.suffix not in ignored_suffixes
    ]
    if not matches:
        return None
    return sorted(matches)[0]


def download_audio(ytid: str, args: argparse.Namespace) -> Path:
    cached_audio = find_cached_audio(args.cache_dir, ytid)
    if cached_audio is not None:
        return cached_audio

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    output_template = args.cache_dir / "%(id)s.%(ext)s"
    command = [
        args.yt_dlp_bin,
        "--quiet",
        "--no-warnings",
        "--no-progress",
        "--no-playlist",
        "-f",
        "bestaudio/best",
        "--retries",
        str(args.download_retries),
        "-o",
        str(output_template),
        "--print",
        "after_move:filepath",
    ]
    if args.cookies is not None:
        command.extend(["--cookies", str(args.cookies.resolve())])
    if args.cookies_from_browser:
        command.extend(["--cookies-from-browser", args.cookies_from_browser])
    command.extend(["--", f"https://www.youtube.com/watch?v={ytid}"])

    try:
        output = run_command(command)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(format_command_error(exc)) from exc

    for line in reversed(output.splitlines()):
        candidate = Path(line.strip())
        if candidate.exists():
            return candidate

    cached_audio = find_cached_audio(args.cache_dir, ytid)
    if cached_audio is not None:
        return cached_audio

    raise RuntimeError(f"yt-dlp finished for {ytid}, but no cached audio file was found.")


def extract_segment(source_audio: Path, request: SegmentRequest, args: argparse.Namespace) -> None:
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = request.duration_seconds
    overwrite_flag = "-y" if args.overwrite else "-n"
    command = [
        args.ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        overwrite_flag,
        "-i",
        str(source_audio),
        "-ss",
        f"{request.start_seconds:.3f}",
        "-t",
        f"{duration:.3f}",
        "-vn",
        "-ac",
        str(args.channels),
        "-ar",
        str(args.sample_rate),
        str(request.output_path),
    ]
    try:
        run_command(command)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(format_command_error(exc)) from exc


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def success_row(request: SegmentRequest, status: str) -> dict[str, str]:
    return {
        "source_manifest": str(request.source_manifest),
        "class_name": request.class_name,
        "YTID": request.ytid,
        "start_seconds": f"{request.start_seconds:.3f}",
        "end_seconds": f"{request.end_seconds:.3f}",
        "positive_labels": request.positive_labels,
        "output_path": str(request.output_path),
        "status": status,
    }


def error_row(request: SegmentRequest, error: str) -> dict[str, str]:
    return {
        "source_manifest": str(request.source_manifest),
        "class_name": request.class_name,
        "YTID": request.ytid,
        "start_seconds": f"{request.start_seconds:.3f}",
        "end_seconds": f"{request.end_seconds:.3f}",
        "positive_labels": request.positive_labels,
        "output_path": str(request.output_path),
        "error": error,
    }


def print_dry_run(requests: list[SegmentRequest]) -> None:
    grouped = group_by_video(requests)
    print(f"dry run: {len(requests)} segments across {len(grouped)} videos")
    preview = requests[: min(5, len(requests))]
    for request in preview:
        try:
            rel_output = request.output_path.relative_to(REPO_ROOT)
        except ValueError:
            rel_output = request.output_path
        print(
            f"{request.class_name}: {request.ytid} "
            f"{request.start_seconds:.3f}-{request.end_seconds:.3f} -> {rel_output}"
        )
    if len(requests) > len(preview):
        print(f"... {len(requests) - len(preview)} more segments")


def main() -> int:
    args = parse_args()
    if args.cookies is not None and args.cookies_from_browser:
        raise ValueError("Use either --cookies or --cookies-from-browser, not both.")

    manifests = resolve_manifests(args.manifests)
    requests = load_segment_requests(manifests, args.output_dir.resolve(), args.limit)

    if not requests:
        print("No segments found in the selected manifests.")
        return 0

    if args.dry_run:
        print_dry_run(requests)
        return 0

    args.output_dir = args.output_dir.resolve()
    args.cache_dir = args.cache_dir.resolve()
    args.summary_path = args.summary_path.resolve()
    args.error_log = args.error_log.resolve()
    args.yt_dlp_bin = resolve_binary(
        args.yt_dlp_bin,
        [REPO_ROOT / ".venv" / "bin" / "yt-dlp"],
        ["yt-dlp"],
        "yt-dlp",
    )
    args.ffmpeg_bin = resolve_ffmpeg_binary(args.ffmpeg_bin)

    grouped_requests = group_by_video(requests)
    successful_rows: list[dict[str, str]] = []
    failed_rows: list[dict[str, str]] = []
    completed_segments = 0

    print(f"segments: {len(requests)}")
    print(f"videos: {len(grouped_requests)}")
    print(f"output_dir: {args.output_dir}")
    print(f"cache_dir: {args.cache_dir}")

    for video_index, (ytid, video_requests) in enumerate(grouped_requests.items(), start=1):
        pending_requests = []
        for request in video_requests:
            if request.output_path.exists() and not args.overwrite:
                successful_rows.append(success_row(request, "existing"))
                completed_segments += 1
                continue
            pending_requests.append(request)

        if not pending_requests:
            print(f"[{video_index}/{len(grouped_requests)}] {ytid}: all segments already exist")
            continue

        print(f"[{video_index}/{len(grouped_requests)}] {ytid}: download + extract {len(pending_requests)} segment(s)")
        source_audio: Path | None = None
        try:
            source_audio = download_audio(ytid, args)
        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            for request in pending_requests:
                failed_rows.append(error_row(request, message))
                completed_segments += 1
            print(f"  failed: {message}")
        else:
            for request in pending_requests:
                try:
                    extract_segment(source_audio, request, args)
                except Exception as exc:  # noqa: BLE001
                    failed_rows.append(error_row(request, str(exc)))
                else:
                    successful_rows.append(success_row(request, "created"))
                finally:
                    completed_segments += 1
        finally:
            if args.cleanup_cache and source_audio is not None and source_audio.exists():
                source_audio.unlink()

        print(f"  progress: {completed_segments}/{len(requests)} segments handled")

    write_csv(
        args.summary_path,
        [
            "source_manifest",
            "class_name",
            "YTID",
            "start_seconds",
            "end_seconds",
            "positive_labels",
            "output_path",
            "status",
        ],
        successful_rows,
    )
    write_csv(
        args.error_log,
        [
            "source_manifest",
            "class_name",
            "YTID",
            "start_seconds",
            "end_seconds",
            "positive_labels",
            "output_path",
            "error",
        ],
        failed_rows,
    )

    print(f"successes: {len(successful_rows)} -> {args.summary_path}")
    print(f"errors: {len(failed_rows)} -> {args.error_log}")
    return 1 if failed_rows else 0


if __name__ == "__main__":
    sys.exit(main())
