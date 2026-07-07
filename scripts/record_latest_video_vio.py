#!/usr/bin/env python3
"""Record color video at a fixed rate using latest() and log synchronized VIO."""

from __future__ import annotations

import argparse
import ctypes
import csv
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from threading import Event
from typing import TextIO

import cv2
import numpy as np

from insight9_umi_camera import HeadCameraImage, Insight9HeadCamera
from insight9_native import VioSample

try:
    _LIBC = ctypes.CDLL(None)
except Exception:
    _LIBC = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds to record. 0 means until Ctrl+C.")
    parser.add_argument("--fps", type=float, default=30.0, help="Fixed sampling/video FPS.")
    parser.add_argument("--library", default=None, help="Path to libinsight9.so.")
    parser.add_argument("--codec", default="mp4v", help="OpenCV fourcc, e.g. mp4v, avc1, XVID, MJPG.")
    parser.add_argument("--warmup", type=float, default=1.0, help="Seconds to wait for first image/VIO.")
    parser.add_argument(
        "--bad-frame-policy",
        choices=("skip", "hold", "black"),
        default="hold",
        help=(
            "What to do when a color MJPEG frame is invalid or cannot be decoded: "
            "hold the last good frame, skip it, or write a black frame."
        ),
    )
    parser.add_argument(
        "--no-strict-jpeg",
        action="store_true",
        help="Let OpenCV try to decode MJPEG frames even when SOI/EOI marker validation fails.",
    )
    parser.add_argument(
        "--allow-libjpeg-warnings",
        action="store_true",
        help="Keep frames even when libjpeg reports warnings while OpenCV decodes MJPEG.",
    )
    parser.add_argument(
        "--allow-missing-vio",
        action="store_true",
        help="Write video frames even when VIO is missing.",
    )
    return parser.parse_args()


class CsvWriter:
    def __init__(self, path: Path) -> None:
        self.file: TextIO = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(
            self.file,
            fieldnames=[
                "frame_index",
                "sample_host_time_ns",
                "image_name",
                "image_timestamp_us",
                "image_host_time_ns",
                "image_frame_index",
                "image_width",
                "image_height",
                "image_status",
                "image_status_detail",
                "written_image_frame_index",
                "written_image_timestamp_us",
                "written_image_host_time_ns",
                "vio_timestamp_us",
                "vio_host_time_ns",
                "px",
                "py",
                "pz",
                "qx",
                "qy",
                "qz",
                "qw",
                "has_vio",
            ],
        )
        self.writer.writeheader()

    def write(
        self,
        frame_index: int,
        sample_host_time_ns: int,
        image: HeadCameraImage,
        vio: VioSample | None,
        image_status: str,
        image_status_detail: str,
        written_image: HeadCameraImage | None,
    ) -> None:
        row = {
            "frame_index": frame_index,
            "sample_host_time_ns": sample_host_time_ns,
            "image_name": image.name,
            "image_timestamp_us": image.timestamp_us,
            "image_host_time_ns": image.host_time_ns,
            "image_frame_index": image.frame_index,
            "image_width": image.width,
            "image_height": image.height,
            "image_status": image_status,
            "image_status_detail": image_status_detail,
            "written_image_frame_index": written_image.frame_index if written_image is not None else "",
            "written_image_timestamp_us": written_image.timestamp_us if written_image is not None else "",
            "written_image_host_time_ns": written_image.host_time_ns if written_image is not None else "",
            "has_vio": vio is not None,
        }
        if vio is not None:
            row.update(
                {
                    "vio_timestamp_us": vio.timestamp_us,
                    "vio_host_time_ns": vio.host_time_ns,
                    "px": vio.px,
                    "py": vio.py,
                    "pz": vio.pz,
                    "qx": vio.qx,
                    "qy": vio.qy,
                    "qz": vio.qz,
                    "qw": vio.qw,
                }
            )
        else:
            row.update(
                {
                    "vio_timestamp_us": "",
                    "vio_host_time_ns": "",
                    "px": "",
                    "py": "",
                    "pz": "",
                    "qx": "",
                    "qy": "",
                    "qz": "",
                    "qw": "",
                }
            )
        self.writer.writerow(row)

    def close(self) -> None:
        self.file.flush()
        self.file.close()


def jpeg_payload(data: bytes) -> tuple[bytes | None, str]:
    if len(data) < 4:
        return None, "too_short"
    if data[:2] != b"\xff\xd8":
        return None, "missing_soi"

    i = 2
    while i < len(data):
        if data[i] != 0xFF:
            return None, f"expected_marker_at_{i}"
        while i < len(data) and data[i] == 0xFF:
            i += 1
        if i >= len(data):
            return None, "missing_marker_after_ff"

        marker = data[i]
        i += 1
        if marker == 0xD9:
            return data[:i], "ok"
        if marker == 0xDA:
            if i + 2 > len(data):
                return None, "truncated_sos_length"
            segment_length = int.from_bytes(data[i : i + 2], "big")
            if segment_length < 2:
                return None, "invalid_sos_length"
            scan_start = i + segment_length
            if scan_start > len(data):
                return None, "truncated_sos_segment"
            end = data.find(b"\xff\xd9", scan_start)
            if end < 0:
                return None, "missing_eoi"
            return data[: end + 2], "ok"
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            continue

        if i + 2 > len(data):
            return None, f"truncated_segment_length_0x{marker:02x}"
        segment_length = int.from_bytes(data[i : i + 2], "big")
        if segment_length < 2:
            return None, f"invalid_segment_length_0x{marker:02x}"
        segment_end = i + segment_length
        if segment_end > len(data):
            return None, f"truncated_segment_0x{marker:02x}"
        i = segment_end

    return None, "missing_eoi"


def flush_stderr() -> None:
    sys.stderr.flush()
    if _LIBC is not None:
        try:
            _LIBC.fflush(None)
        except Exception:
            pass


def imdecode_with_warning_capture(encoded: np.ndarray) -> tuple[np.ndarray | None, str]:
    saved_stderr_fd = os.dup(2)
    try:
        with tempfile.TemporaryFile() as stderr_file:
            os.dup2(stderr_file.fileno(), 2)
            try:
                frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                flush_stderr()
            finally:
                os.dup2(saved_stderr_fd, 2)
            stderr_file.seek(0)
            stderr_text = stderr_file.read().decode("utf-8", errors="replace").strip()
    finally:
        os.close(saved_stderr_fd)
    return frame, stderr_text


def decode_color(
    image: HeadCameraImage,
    *,
    strict_jpeg: bool,
    reject_libjpeg_warnings: bool,
) -> tuple[np.ndarray | None, str, str]:
    if image.pixel_format != "mjpeg":
        return None, "unsupported_format", image.pixel_format
    data = image.data
    if strict_jpeg:
        payload, detail = jpeg_payload(data)
        if payload is None:
            return None, "bad_jpeg", detail
        data = payload
    encoded = np.frombuffer(data, dtype=np.uint8)
    if reject_libjpeg_warnings:
        frame, stderr_text = imdecode_with_warning_capture(encoded)
        if stderr_text and "Corrupt JPEG data" not in stderr_text:
            print(stderr_text, file=sys.stderr)
        if stderr_text and "Corrupt JPEG data" in stderr_text:
            return None, "libjpeg_warning", stderr_text.splitlines()[0]
    else:
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        return None, "decode_failed", "cv2.imdecode returned None"
    return frame, "ok", ""


def wait_for_ready(camera: Insight9HeadCamera, timeout: float, require_vio: bool) -> tuple[HeadCameraImage | None, VioSample | None]:
    deadline = time.monotonic() + max(0.0, timeout)
    last_image: HeadCameraImage | None = None
    last_vio: VioSample | None = None
    while time.monotonic() <= deadline:
        snapshot = camera.latest()
        last_image = snapshot.color
        last_vio = snapshot.vio
        if last_image is not None and (last_vio is not None or not require_vio):
            return last_image, last_vio
        time.sleep(0.02)
    return last_image, last_vio


def wait_for_decodable_frame(
    camera: Insight9HeadCamera,
    timeout: float,
    require_vio: bool,
    strict_jpeg: bool,
    reject_libjpeg_warnings: bool,
) -> tuple[HeadCameraImage | None, VioSample | None, np.ndarray | None, str]:
    deadline = time.monotonic() + max(0.0, timeout)
    last_error = "timeout"
    while time.monotonic() <= deadline:
        image, vio = wait_for_ready(camera, timeout=0.05, require_vio=require_vio)
        if image is None:
            last_error = "no_image"
            continue
        if vio is None and require_vio:
            last_error = "no_vio"
            continue
        frame, status, detail = decode_color(
            image,
            strict_jpeg=strict_jpeg,
            reject_libjpeg_warnings=reject_libjpeg_warnings,
        )
        if frame is not None:
            return image, vio, frame, "ok"
        last_error = f"{status}:{detail}"
    return None, None, None, last_error


def main() -> int:
    args = parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be > 0")

    output_dir = Path(args.out).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "color_video.mp4"
    vio_csv_path = output_dir / "video_vio.csv"
    summary_path = output_dir / "summary.json"

    stop_event = Event()

    def stop(signum, frame):
        stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    video_writer: cv2.VideoWriter | None = None
    csv_writer: CsvWriter | None = None
    frames_written = 0
    frames_skipped_no_image = 0
    frames_skipped_no_vio = 0
    frames_skipped_decode = 0
    frames_skipped_bad_jpeg = 0
    frames_skipped_libjpeg_warning = 0
    frames_skipped_no_last_good = 0
    frames_reused_last_good = 0
    frames_black_filled = 0
    started_at = time.monotonic()
    camera: Insight9HeadCamera | None = None
    strict_jpeg = not args.no_strict_jpeg
    reject_libjpeg_warnings = not args.allow_libjpeg_warnings

    try:
        camera = Insight9HeadCamera(library_path=args.library, enable_images=True, enable_imu=False, enable_vio=True)
        camera.start()
        print(f"Using libinsight9: {camera.library_path}")
        print(f"Video devices: {camera.get_video_devices()}")
        print(f"Writing video: {video_path}")
        print(f"Writing VIO CSV: {vio_csv_path}")

        image, vio, first_frame, first_error = wait_for_decodable_frame(
            camera,
            args.warmup,
            require_vio=not args.allow_missing_vio,
            strict_jpeg=strict_jpeg,
            reject_libjpeg_warnings=reject_libjpeg_warnings,
        )
        if image is None:
            raise RuntimeError(f"No decodable color image received ({first_error}). Check camera connection and UVC/native mode.")
        if vio is None and not args.allow_missing_vio:
            raise RuntimeError("No VIO received. Check /dev/hidraw* permissions or run with sudo/udev rules.")
        if first_frame is None:
            raise RuntimeError(f"Failed to decode first MJPEG color frame ({first_error}).")
        height, width = first_frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*args.codec[:4])
        video_writer = cv2.VideoWriter(str(video_path), fourcc, args.fps, (width, height))
        if not video_writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {video_path} codec={args.codec}")
        csv_writer = CsvWriter(vio_csv_path)
        last_good_frame = first_frame
        last_good_image = image

        period = 1.0 / args.fps
        next_tick = time.monotonic()
        record_started_monotonic = next_tick

        while not stop_event.is_set():
            now = time.monotonic()
            if args.duration > 0 and now - record_started_monotonic >= args.duration:
                break
            if now < next_tick:
                time.sleep(min(next_tick - now, 0.005))
                continue

            sample_host_time_ns = time.time_ns()
            snapshot = camera.latest()
            image = snapshot.color
            vio = snapshot.vio
            next_tick += period

            if image is None:
                frames_skipped_no_image += 1
                continue
            if vio is None and not args.allow_missing_vio:
                frames_skipped_no_vio += 1
                continue

            frame, decode_status, decode_detail = decode_color(
                image,
                strict_jpeg=strict_jpeg,
                reject_libjpeg_warnings=reject_libjpeg_warnings,
            )
            if frame is None:
                if decode_status == "bad_jpeg":
                    frames_skipped_bad_jpeg += 1
                elif decode_status == "libjpeg_warning":
                    frames_skipped_libjpeg_warning += 1
                else:
                    frames_skipped_decode += 1

                image_status = decode_status
                written_image: HeadCameraImage | None = None
                if args.bad_frame_policy == "skip":
                    continue
                if args.bad_frame_policy == "hold":
                    if last_good_frame is None:
                        frames_skipped_no_last_good += 1
                        continue
                    frame = last_good_frame
                    written_image = last_good_image
                    image_status = f"held_{decode_status}"
                    frames_reused_last_good += 1
                elif args.bad_frame_policy == "black":
                    frame = np.zeros((height, width, 3), dtype=np.uint8)
                    image_status = f"black_{decode_status}"
                    frames_black_filled += 1
            else:
                image_status = "ok"
                decode_detail = ""
                written_image = image
                last_good_frame = frame
                last_good_image = image

            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

            video_writer.write(frame)
            csv_writer.write(
                frames_written,
                sample_host_time_ns,
                image,
                vio,
                image_status,
                decode_detail,
                written_image,
            )
            frames_written += 1

        elapsed = max(time.monotonic() - record_started_monotonic, 1e-9)
        summary = {
            "video_path": str(video_path),
            "vio_csv_path": str(vio_csv_path),
            "requested_fps": args.fps,
            "duration_sec": elapsed,
            "frames_written": frames_written,
            "actual_fps": frames_written / elapsed,
            "frames_skipped_no_image": frames_skipped_no_image,
            "frames_skipped_no_vio": frames_skipped_no_vio,
            "frames_skipped_decode": frames_skipped_decode,
            "frames_skipped_bad_jpeg": frames_skipped_bad_jpeg,
            "frames_skipped_libjpeg_warning": frames_skipped_libjpeg_warning,
            "frames_skipped_no_last_good": frames_skipped_no_last_good,
            "frames_reused_last_good": frames_reused_last_good,
            "frames_black_filled": frames_black_filled,
            "bad_frame_policy": args.bad_frame_policy,
            "strict_jpeg": strict_jpeg,
            "reject_libjpeg_warnings": reject_libjpeg_warnings,
            "allow_missing_vio": args.allow_missing_vio,
            "codec": args.codec,
            "width": width,
            "height": height,
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if camera is not None:
            camera.close()
        if video_writer is not None:
            video_writer.release()
        if csv_writer is not None:
            csv_writer.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
