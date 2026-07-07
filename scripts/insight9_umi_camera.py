#!/usr/bin/env python3
"""UMI-facing Insight9 head camera interface.

This is the delivery-facing API: it exposes live Insight9 data to Python
callers and intentionally does not save files.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Lock
from typing import Callable

from insight9_native import (
    ImageSample,
    ImuSample,
    Insight9Native,
    V4L2_PIX_FMT_GREY,
    V4L2_PIX_FMT_MJPEG,
    V4L2_PIX_FMT_Z16,
    VioSample,
)


@dataclass(frozen=True)
class HeadCameraImage:
    name: str
    pixel_format: str
    width: int
    height: int
    data: bytes
    timestamp_us: int
    host_time_ns: int
    frame_index: int


@dataclass(frozen=True)
class HeadCameraSnapshot:
    color: HeadCameraImage | None
    mono_left: HeadCameraImage | None
    mono_right: HeadCameraImage | None
    depth: HeadCameraImage | None
    imu: ImuSample | None
    vio: VioSample | None


ImageCallback = Callable[[HeadCameraImage], None]
ImuCallback = Callable[[ImuSample], None]
VioCallback = Callable[[VioSample], None]


class Insight9HeadCamera:
    """High-level live data port for using Insight9 as a UMI head camera."""

    def __init__(
        self,
        library_path: str | os.PathLike[str] | None = None,
        queue_size: int = 8,
        image_callback: ImageCallback | None = None,
        imu_callback: ImuCallback | None = None,
        vio_callback: VioCallback | None = None,
        enable_images: bool = True,
        enable_imu: bool = True,
        enable_vio: bool = True,
    ) -> None:
        self._sdk = Insight9Native(library_path)
        self._queue_size = max(1, queue_size)
        self._image_queue: Queue[HeadCameraImage] = Queue(maxsize=self._queue_size)
        self._imu_queue: Queue[ImuSample] = Queue(maxsize=self._queue_size)
        self._vio_queue: Queue[VioSample] = Queue(maxsize=self._queue_size)
        self._image_callback = image_callback
        self._imu_callback = imu_callback
        self._vio_callback = vio_callback
        self._enable_images = enable_images
        self._enable_imu = enable_imu
        self._enable_vio = enable_vio
        self._lock = Lock()
        self._latest_images: dict[str, HeadCameraImage] = {}
        self._latest_imu: ImuSample | None = None
        self._latest_vio: VioSample | None = None
        self._frame_counts: Counter[str] = Counter()
        self._started = False

    @property
    def library_path(self):
        return self._sdk.library_path

    def start(self) -> None:
        if self._started:
            return
        self._sdk.start(
            image_callback=self._on_sdk_image if self._enable_images else None,
            imu_callback=self._on_sdk_imu if self._enable_imu else None,
            vio_callback=self._on_sdk_vio if self._enable_vio else None,
        )
        self._started = True

    def stop(self) -> None:
        self._sdk.stop()
        self._started = False

    def close(self) -> None:
        self._sdk.close()
        self._started = False

    def __enter__(self) -> "Insight9HeadCamera":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def get_video_devices(self) -> dict[int, str]:
        return self._sdk.get_video_devices()

    def latest(self) -> HeadCameraSnapshot:
        with self._lock:
            return HeadCameraSnapshot(
                color=self._latest_images.get("color"),
                mono_left=self._latest_images.get("mono_left"),
                mono_right=self._latest_images.get("mono_right"),
                depth=self._latest_images.get("depth"),
                imu=self._latest_imu,
                vio=self._latest_vio,
            )

    def read_image(self, timeout: float | None = None) -> HeadCameraImage | None:
        return _queue_get(self._image_queue, timeout)

    def read_imu(self, timeout: float | None = None) -> ImuSample | None:
        return _queue_get(self._imu_queue, timeout)

    def read_vio(self, timeout: float | None = None) -> VioSample | None:
        return _queue_get(self._vio_queue, timeout)

    def set_callbacks(
        self,
        image_callback: ImageCallback | None = None,
        imu_callback: ImuCallback | None = None,
        vio_callback: VioCallback | None = None,
    ) -> None:
        self._image_callback = image_callback
        self._imu_callback = imu_callback
        self._vio_callback = vio_callback

    def _on_sdk_image(self, sample: ImageSample) -> None:
        for image in self._split_image_sample(sample):
            with self._lock:
                self._latest_images[image.name] = image
            _put_drop_oldest(self._image_queue, image)
            if self._image_callback is not None:
                self._image_callback(image)

    def _on_sdk_imu(self, sample: ImuSample) -> None:
        with self._lock:
            self._latest_imu = sample
        _put_drop_oldest(self._imu_queue, sample)
        if self._imu_callback is not None:
            self._imu_callback(sample)

    def _on_sdk_vio(self, sample: VioSample) -> None:
        with self._lock:
            self._latest_vio = sample
        _put_drop_oldest(self._vio_queue, sample)
        if self._vio_callback is not None:
            self._vio_callback(sample)

    def _split_image_sample(self, sample: ImageSample) -> list[HeadCameraImage]:
        if sample.format == V4L2_PIX_FMT_MJPEG:
            return [
                self._make_image(
                    "color",
                    "mjpeg",
                    sample.width,
                    sample.height,
                    sample.data,
                    sample.timestamp_us,
                    sample.host_time_ns,
                )
            ]

        if sample.format == V4L2_PIX_FMT_GREY:
            return self._split_stereo_mono(sample)

        if sample.format == V4L2_PIX_FMT_Z16:
            image_height = max(0, sample.height - 2)
            size = sample.width * image_height * 2
            return [
                self._make_image(
                    "depth",
                    "z16",
                    sample.width,
                    image_height,
                    sample.data[:size],
                    sample.timestamp_us,
                    sample.host_time_ns,
                )
            ]

        return [
            self._make_image(
                f"cam{sample.cam_id}",
                f"fourcc_{sample.format:08x}",
                sample.width,
                sample.height,
                sample.data,
                sample.timestamp_us,
                sample.host_time_ns,
            )
        ]

    def _split_stereo_mono(self, sample: ImageSample) -> list[HeadCameraImage]:
        if sample.height > 2 and (sample.height - 1) % 2 == 0:
            half_height = (sample.height - 1) // 2
            frame_size = sample.width * half_height
            left = sample.data[:frame_size]
            right = sample.data[frame_size : frame_size * 2]
            right_timestamp = sample.right_timestamp_us or sample.timestamp_us
            return [
                self._make_image(
                    "mono_left",
                    "grey8",
                    sample.width,
                    half_height,
                    left,
                    sample.timestamp_us,
                    sample.host_time_ns,
                ),
                self._make_image(
                    "mono_right",
                    "grey8",
                    sample.width,
                    half_height,
                    right,
                    right_timestamp,
                    sample.host_time_ns,
                ),
            ]

        image_height = max(0, sample.height - 1)
        size = sample.width * image_height
        return [
            self._make_image(
                "mono",
                "grey8",
                sample.width,
                image_height,
                sample.data[:size],
                sample.timestamp_us,
                sample.host_time_ns,
            )
        ]

    def _make_image(
        self,
        name: str,
        pixel_format: str,
        width: int,
        height: int,
        data: bytes,
        timestamp_us: int,
        host_time_ns: int,
    ) -> HeadCameraImage:
        self._frame_counts[name] += 1
        return HeadCameraImage(
            name=name,
            pixel_format=pixel_format,
            width=width,
            height=height,
            data=data,
            timestamp_us=timestamp_us,
            host_time_ns=host_time_ns,
            frame_index=self._frame_counts[name] - 1,
        )


def _queue_get(queue: Queue, timeout: float | None):
    try:
        if timeout is None:
            return queue.get()
        return queue.get(timeout=timeout)
    except Empty:
        return None


def _put_drop_oldest(queue: Queue, item: object) -> None:
    try:
        queue.put_nowait(item)
        return
    except Full:
        pass

    try:
        queue.get_nowait()
    except Empty:
        pass
    queue.put_nowait(item)
