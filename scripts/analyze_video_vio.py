#!/usr/bin/env python3
"""Analyze and visualize video_vio.csv from record_latest_video_vio.py."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def resolve_path(path: str) -> Path:
    return Path(path).expanduser().resolve()


def parse_bool(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def parse_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def read_summary(capture_path: Path) -> dict[str, Any]:
    summary_path = capture_path / "summary.json"
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def read_video_vio_rows(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: dict[str, Any] = {
                "frame_index": int(raw["frame_index"]),
                "sample_host_time_ns": int(raw["sample_host_time_ns"]),
                "image_name": raw.get("image_name", ""),
                "image_timestamp_us": parse_int(raw.get("image_timestamp_us")),
                "image_host_time_ns": parse_int(raw.get("image_host_time_ns")),
                "image_frame_index": parse_int(raw.get("image_frame_index")),
                "image_width": parse_int(raw.get("image_width")),
                "image_height": parse_int(raw.get("image_height")),
                "image_status": raw.get("image_status", "ok"),
                "image_status_detail": raw.get("image_status_detail", ""),
                "written_image_frame_index": parse_int(raw.get("written_image_frame_index")),
                "written_image_timestamp_us": parse_int(raw.get("written_image_timestamp_us")),
                "written_image_host_time_ns": parse_int(raw.get("written_image_host_time_ns")),
                "has_vio": parse_bool(raw.get("has_vio")),
            }
            if row["has_vio"]:
                row.update(
                    {
                        "vio_timestamp_us": parse_int(raw.get("vio_timestamp_us")),
                        "vio_host_time_ns": parse_int(raw.get("vio_host_time_ns")),
                        "px": parse_float(raw.get("px")),
                        "py": parse_float(raw.get("py")),
                        "pz": parse_float(raw.get("pz")),
                        "qx": parse_float(raw.get("qx")),
                        "qy": parse_float(raw.get("qy")),
                        "qz": parse_float(raw.get("qz")),
                        "qw": parse_float(raw.get("qw")),
                    }
                )
            rows.append(row)
    return rows


def distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def quaternion_angle(q0: tuple[float, float, float, float], q1: tuple[float, float, float, float]) -> float:
    dot = sum(a * b for a, b in zip(q0, q1))
    dot = max(-1.0, min(1.0, abs(dot)))
    return 2.0 * math.acos(dot)


def stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "max": None, "mean": None}
    return {
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def interval_stats_ns(stamps_ns: list[int]) -> dict[str, float | None]:
    intervals_ms = [
        (stamps_ns[i] - stamps_ns[i - 1]) / 1e6
        for i in range(1, len(stamps_ns))
        if stamps_ns[i] > stamps_ns[i - 1]
    ]
    result = stats(intervals_ms)
    return {
        "min_interval_ms": result["min"],
        "max_interval_ms": result["max"],
        "mean_interval_ms": result["mean"],
    }


def relative_sample_times(rows: list[dict[str, Any]]) -> list[float]:
    if not rows:
        return []
    t0 = rows[0]["sample_host_time_ns"]
    return [(row["sample_host_time_ns"] - t0) / 1e9 for row in rows]


def vio_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    required = ("px", "py", "pz", "qx", "qy", "qz", "qw")
    return [row for row in rows if row.get("has_vio") and all(row.get(key) is not None for key in required)]


def positions(rows: list[dict[str, Any]]) -> list[tuple[float, float, float]]:
    return [(float(row["px"]), float(row["py"]), float(row["pz"])) for row in rows]


def quaternions(rows: list[dict[str, Any]]) -> list[tuple[float, float, float, float]]:
    return [(float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])) for row in rows]


def inspect_video(summary: dict[str, Any], capture_path: Path) -> dict[str, Any]:
    video_value = summary.get("video_path")
    video_path = Path(video_value) if video_value else capture_path / "color_video.mp4"
    if not video_path.is_absolute():
        video_path = capture_path / video_path
    if not video_path.exists():
        fallback = capture_path / "color_video.mp4"
        video_path = fallback if fallback.exists() else video_path

    result: dict[str, Any] = {"path": str(video_path), "exists": video_path.exists()}
    if not video_path.exists():
        return result

    try:
        import cv2
    except ImportError as exc:
        result["inspect_error"] = f"cv2 not available: {exc}"
        return result

    cap = cv2.VideoCapture(str(video_path))
    try:
        result.update(
            {
                "opened": cap.isOpened(),
                "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else None,
                "fps": cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else None,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.isOpened() else None,
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap.isOpened() else None,
            }
        )
    finally:
        cap.release()
    return result


def compute_metrics(capture_path: Path, name: str, rows: list[dict[str, Any]], summary: dict[str, Any]) -> dict[str, Any]:
    vrows = vio_rows(rows)
    pos = positions(vrows)
    quat = quaternions(vrows)
    sample_stamps = [row["sample_host_time_ns"] for row in rows]
    sample_duration = (sample_stamps[-1] - sample_stamps[0]) / 1e9 if len(sample_stamps) >= 2 else 0.0
    sample_rate = (len(rows) - 1) / sample_duration if sample_duration > 0 and len(rows) >= 2 else None

    image_frame_indexes = [row["image_frame_index"] for row in rows if row.get("image_frame_index") is not None]
    image_status_counts = Counter(row.get("image_status", "ok") or "ok" for row in rows)
    image_status_detail_counts = Counter(
        row.get("image_status_detail", "") for row in rows if row.get("image_status_detail")
    )
    sync_deltas_ms = [
        (row["vio_host_time_ns"] - row["image_host_time_ns"]) / 1e6
        for row in vrows
        if row.get("vio_host_time_ns") is not None and row.get("image_host_time_ns") is not None
    ]

    metrics: dict[str, Any] = {
        "name": name,
        "capture_path": str(capture_path),
        "csv_path": str(capture_path / "video_vio.csv"),
        "video": inspect_video(summary, capture_path),
        "summary": summary,
        "csv_rows": len(rows),
        "frames_with_vio": len(vrows),
        "frames_missing_vio": len(rows) - len(vrows),
        "sample_duration_sec": sample_duration,
        "sample_rate_hz": sample_rate,
        "sample_interval": interval_stats_ns(sample_stamps),
        "image": {
            "unique_image_frame_indexes": len(set(image_frame_indexes)),
            "reused_image_frame_count": len(image_frame_indexes) - len(set(image_frame_indexes)),
            "widths": sorted({row["image_width"] for row in rows if row.get("image_width") is not None}),
            "heights": sorted({row["image_height"] for row in rows if row.get("image_height") is not None}),
            "names": sorted({row["image_name"] for row in rows if row.get("image_name")}),
            "status_counts": dict(sorted(image_status_counts.items())),
            "status_detail_counts": dict(sorted(image_status_detail_counts.items())),
        },
        "bad_frames": {
            "frames_skipped_bad_jpeg": summary.get("frames_skipped_bad_jpeg", 0),
            "frames_skipped_libjpeg_warning": summary.get("frames_skipped_libjpeg_warning", 0),
            "frames_skipped_decode": summary.get("frames_skipped_decode", 0),
            "frames_reused_last_good": summary.get("frames_reused_last_good", 0),
            "frames_black_filled": summary.get("frames_black_filled", 0),
            "bad_frame_policy": summary.get("bad_frame_policy"),
            "strict_jpeg": summary.get("strict_jpeg"),
            "reject_libjpeg_warnings": summary.get("reject_libjpeg_warnings"),
        },
        "sync": {
            "vio_minus_image_host_ms": stats(sync_deltas_ms),
            "mean_abs_vio_minus_image_host_ms": (
                sum(abs(value) for value in sync_deltas_ms) / len(sync_deltas_ms) if sync_deltas_ms else None
            ),
        },
    }

    if pos:
        p0 = pos[0]
        pn = pos[-1]
        q0 = quat[0]
        qn = quat[-1]
        distances = [distance(p0, p) for p in pos]
        angles = [math.degrees(quaternion_angle(q0, q)) for q in quat]
        path_length = sum(distance(pos[i - 1], pos[i]) for i in range(1, len(pos)))
        metrics["vio"] = {
            "start_xyz_m": p0,
            "end_xyz_m": pn,
            "end_to_start_translation_m": distance(p0, pn),
            "max_distance_from_start_m": max(distances),
            "mean_distance_from_start_m": sum(distances) / len(distances),
            "approx_path_length_m": path_length,
            "axis_range_x_m": max(p[0] for p in pos) - min(p[0] for p in pos),
            "axis_range_y_m": max(p[1] for p in pos) - min(p[1] for p in pos),
            "axis_range_z_m": max(p[2] for p in pos) - min(p[2] for p in pos),
            "end_orientation_delta_deg": math.degrees(quaternion_angle(q0, qn)),
            "max_orientation_delta_deg": max(angles),
        }
    else:
        metrics["vio"] = {}

    metrics["quality_checks"] = compute_quality_checks(metrics)
    return metrics


def compute_quality_checks(metrics: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    csv_rows = metrics.get("csv_rows", 0)
    frames_missing_vio = metrics.get("frames_missing_vio", 0)
    requested_fps = metrics.get("summary", {}).get("requested_fps")
    sample_rate = metrics.get("sample_rate_hz")
    summary_frames = metrics.get("summary", {}).get("frames_written")
    video_frames = metrics.get("video", {}).get("frame_count")

    checks["csv_has_rows"] = {
        "status": "pass" if csv_rows > 0 else "fail",
        "value": csv_rows,
    }
    checks["all_frames_have_vio"] = {
        "status": "pass" if frames_missing_vio == 0 else "warn",
        "missing": frames_missing_vio,
    }
    checks["summary_matches_csv"] = {
        "status": "pass" if summary_frames is None or summary_frames == csv_rows else "warn",
        "summary_frames": summary_frames,
        "csv_rows": csv_rows,
    }
    checks["video_matches_csv"] = {
        "status": "pass" if video_frames is None or video_frames == csv_rows else "warn",
        "video_frames": video_frames,
        "csv_rows": csv_rows,
    }
    bad_image_rows = sum(
        count
        for status, count in metrics.get("image", {}).get("status_counts", {}).items()
        if status not in {"ok"}
    )
    checks["image_status_ok"] = {
        "status": "pass" if bad_image_rows == 0 else "warn",
        "bad_image_rows": bad_image_rows,
        "status_counts": metrics.get("image", {}).get("status_counts", {}),
    }
    skipped_or_filled_bad_frames = sum(
        int(metrics.get("bad_frames", {}).get(key, 0) or 0)
        for key in (
            "frames_skipped_bad_jpeg",
            "frames_skipped_libjpeg_warning",
            "frames_skipped_decode",
            "frames_reused_last_good",
            "frames_black_filled",
        )
    )
    checks["bad_frame_summary"] = {
        "status": "pass" if skipped_or_filled_bad_frames == 0 else "warn",
        "bad_frames": skipped_or_filled_bad_frames,
        "summary": metrics.get("bad_frames", {}),
    }
    if isinstance(requested_fps, (int, float)) and isinstance(sample_rate, (int, float)) and requested_fps > 0:
        error_percent = abs(sample_rate - requested_fps) / requested_fps * 100.0
        checks["sample_rate_close_to_requested"] = {
            "status": "pass" if error_percent <= 5.0 else "warn",
            "requested_fps": requested_fps,
            "sample_rate_hz": sample_rate,
            "error_percent": error_percent,
        }

    failed = [key for key, value in checks.items() if value["status"] == "fail"]
    warned = [key for key, value in checks.items() if value["status"] == "warn"]
    return {
        "overall": "fail" if failed else "warn" if warned else "pass",
        "failed": failed,
        "warned": warned,
        "checks": checks,
    }


def save_xy_plot(pos: list[tuple[float, float, float]], out_dir: Path, name: str) -> Path | None:
    if not pos:
        return None
    xs = [p[0] for p in pos]
    ys = [p[1] for p in pos]
    path = out_dir / f"{name}_trajectory_xy.png"
    plt.figure(figsize=(7, 6))
    plt.plot(xs, ys, linewidth=1.6, color="#1f77b4")
    plt.scatter([xs[0]], [ys[0]], color="#2ca02c", label="start", zorder=3)
    plt.scatter([xs[-1]], [ys[-1]], color="#d62728", label="end", zorder=3)
    plt.axis("equal")
    plt.grid(True, alpha=0.35)
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title(f"{name} VIO trajectory - XY")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def save_3d_plot(pos: list[tuple[float, float, float]], out_dir: Path, name: str) -> Path | None:
    if not pos:
        return None
    xs = [p[0] for p in pos]
    ys = [p[1] for p in pos]
    zs = [p[2] for p in pos]
    path = out_dir / f"{name}_trajectory_3d.png"
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(xs, ys, zs, linewidth=1.4, color="#1f77b4")
    ax.scatter([xs[0]], [ys[0]], [zs[0]], color="#2ca02c", label="start")
    ax.scatter([xs[-1]], [ys[-1]], [zs[-1]], color="#d62728", label="end")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"{name} VIO trajectory - 3D")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def save_position_plot(
    pos: list[tuple[float, float, float]], times: list[float], out_dir: Path, name: str
) -> Path | None:
    if not pos:
        return None
    path = out_dir / f"{name}_position_xyz.png"
    plt.figure(figsize=(8, 4.8))
    plt.plot(times, [p[0] for p in pos], label="px", linewidth=1.2)
    plt.plot(times, [p[1] for p in pos], label="py", linewidth=1.2)
    plt.plot(times, [p[2] for p in pos], label="pz", linewidth=1.2)
    plt.grid(True, alpha=0.35)
    plt.xlabel("Time (s)")
    plt.ylabel("Position (m)")
    plt.title(f"{name} VIO position")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def save_distance_plot(
    pos: list[tuple[float, float, float]], times: list[float], out_dir: Path, name: str
) -> Path | None:
    if not pos:
        return None
    p0 = pos[0]
    distances = [distance(p0, p) for p in pos]
    path = out_dir / f"{name}_distance_from_start.png"
    plt.figure(figsize=(8, 4.5))
    plt.plot(times, distances, linewidth=1.5, color="#9467bd")
    plt.grid(True, alpha=0.35)
    plt.xlabel("Time (s)")
    plt.ylabel("Distance from start (m)")
    plt.title(f"{name} distance from start")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def save_orientation_plot(
    quat: list[tuple[float, float, float, float]], times: list[float], out_dir: Path, name: str
) -> Path | None:
    if not quat:
        return None
    q0 = quat[0]
    angles = [math.degrees(quaternion_angle(q0, q)) for q in quat]
    path = out_dir / f"{name}_orientation_delta.png"
    plt.figure(figsize=(8, 4.5))
    plt.plot(times, angles, linewidth=1.5, color="#ff7f0e")
    plt.grid(True, alpha=0.35)
    plt.xlabel("Time (s)")
    plt.ylabel("Orientation delta from start (deg)")
    plt.title(f"{name} orientation delta")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def save_sync_plot(vrows: list[dict[str, Any]], times: list[float], out_dir: Path, name: str) -> Path | None:
    deltas = [
        (row["vio_host_time_ns"] - row["image_host_time_ns"]) / 1e6
        for row in vrows
        if row.get("vio_host_time_ns") is not None and row.get("image_host_time_ns") is not None
    ]
    if not deltas:
        return None
    path = out_dir / f"{name}_image_vio_host_delta.png"
    plt.figure(figsize=(8, 4.5))
    plt.plot(times[: len(deltas)], deltas, linewidth=1.1, color="#2ca02c")
    plt.axhline(0.0, color="#555555", linewidth=0.8)
    plt.grid(True, alpha=0.35)
    plt.xlabel("Time (s)")
    plt.ylabel("VIO host time - image host time (ms)")
    plt.title(f"{name} image/VIO host timestamp delta")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def save_timing_plot(rows: list[dict[str, Any]], out_dir: Path, name: str, requested_fps: float | None) -> Path | None:
    if len(rows) < 2:
        return None
    intervals_ms = [
        (rows[i]["sample_host_time_ns"] - rows[i - 1]["sample_host_time_ns"]) / 1e6 for i in range(1, len(rows))
    ]
    path = out_dir / f"{name}_sample_intervals.png"
    plt.figure(figsize=(8, 4.5))
    plt.plot([row["frame_index"] for row in rows[1:]], intervals_ms, linewidth=1.1, color="#d62728")
    if requested_fps and requested_fps > 0:
        plt.axhline(1000.0 / requested_fps, color="#555555", linewidth=0.9, linestyle="--", label="target")
        plt.legend()
    plt.grid(True, alpha=0.35)
    plt.xlabel("Video frame index")
    plt.ylabel("Sample interval (ms)")
    plt.title(f"{name} fixed-rate sample timing")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def write_metrics_json(metrics: dict[str, Any], out_dir: Path, name: str) -> Path:
    path = out_dir / f"metrics_{name}.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def write_metrics_csv(metrics: dict[str, Any], out_dir: Path, name: str) -> Path:
    path = out_dir / f"metrics_{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        flatten_metrics(writer, "", metrics)
    return path


def flatten_metrics(writer: csv.writer, prefix: str, value: Any) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            flatten_metrics(writer, next_prefix, nested)
        return
    if isinstance(value, (list, tuple)):
        writer.writerow([prefix, json.dumps(value, ensure_ascii=False)])
        return
    writer.writerow([prefix, value])


def analyze(capture_path: Path, out_root: Path, name: str) -> tuple[dict[str, Any], list[Path]]:
    csv_path = capture_path / "video_vio.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing video_vio.csv: {csv_path}")

    rows = read_video_vio_rows(csv_path)
    summary = read_summary(capture_path)
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    vrows = vio_rows(rows)
    pos = positions(vrows)
    quat = quaternions(vrows)
    all_times = relative_sample_times(rows)
    first_sample_ns = rows[0]["sample_host_time_ns"] if rows else 0
    vio_times = [(row["sample_host_time_ns"] - first_sample_ns) / 1e9 for row in vrows]
    requested_fps = summary.get("requested_fps") if isinstance(summary.get("requested_fps"), (int, float)) else None

    metrics = compute_metrics(capture_path, name, rows, summary)
    generated: list[Path] = []
    for path in [
        save_xy_plot(pos, out_dir, name),
        save_3d_plot(pos, out_dir, name),
        save_position_plot(pos, vio_times, out_dir, name),
        save_distance_plot(pos, vio_times, out_dir, name),
        save_orientation_plot(quat, vio_times, out_dir, name),
        save_sync_plot(vrows, vio_times, out_dir, name),
        save_timing_plot(rows, out_dir, name, requested_fps),
        write_metrics_json(metrics, out_dir, name),
        write_metrics_csv(metrics, out_dir, name),
    ]:
        if path is not None:
            generated.append(path)
    return metrics, generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, help="Directory containing video_vio.csv and summary.json.")
    parser.add_argument("--name", default=None, help="Analysis name. Defaults to capture directory name.")
    parser.add_argument("--out", default="results_video_vio", help="Output root directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    capture_path = resolve_path(args.capture)
    if not capture_path.exists():
        raise FileNotFoundError(capture_path)
    name = args.name or capture_path.name
    out_root = resolve_path(args.out)

    metrics, generated = analyze(capture_path, out_root, name)
    print(f"Analyzed: {capture_path}")
    print(f"Output: {out_root / name}")
    print(f"CSV rows: {metrics['csv_rows']}")
    print(f"Frames with VIO: {metrics['frames_with_vio']}")
    print(f"Sample rate: {metrics['sample_rate_hz']:.3f} Hz" if metrics["sample_rate_hz"] else "Sample rate: n/a")
    print(f"Quality: {metrics['quality_checks']['overall']}")
    if metrics["quality_checks"]["failed"]:
        print(f"Failed checks: {metrics['quality_checks']['failed']}")
    if metrics["quality_checks"]["warned"]:
        print(f"Warnings: {metrics['quality_checks']['warned']}")
    print("Generated:")
    for path in generated:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
