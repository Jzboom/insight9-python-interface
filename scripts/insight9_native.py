#!/usr/bin/env python3
"""ctypes wrapper for the Looper Robotics Insight9 Linux native SDK.

This module talks to the official UVC/HID SDK through ``libinsight9.so``.
It does not depend on ROS 2.
"""

from __future__ import annotations

import ctypes
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


V4L2_PIX_FMT_MJPEG = 0x47504A4D
V4L2_PIX_FMT_GREY = 0x59455247
V4L2_PIX_FMT_Z16 = 0x2036315A


def fourcc_to_string(value: int) -> str:
    data = bytes((value >> (8 * i)) & 0xFF for i in range(4))
    return data.decode("latin1", errors="replace").rstrip()


def format_name(value: int) -> str:
    if value == V4L2_PIX_FMT_MJPEG:
        return "MJPEG"
    if value == V4L2_PIX_FMT_GREY:
        return "GREY"
    if value == V4L2_PIX_FMT_Z16:
        return "Z16"
    return fourcc_to_string(value) or f"0x{value:08x}"


@dataclass(frozen=True)
class ImageSample:
    cam_id: int
    data: bytes
    width: int
    height: int
    format: int
    timestamp_us: int
    right_timestamp_us: int
    host_time_ns: int


@dataclass(frozen=True)
class ImuSample:
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float
    timestamp_us: int
    host_time_ns: int


@dataclass(frozen=True)
class VioSample:
    px: float
    py: float
    pz: float
    qx: float
    qy: float
    qz: float
    qw: float
    timestamp_us: int
    host_time_ns: int


class CameraParams(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("cam_id", ctypes.c_uint8),
        ("resolution", ctypes.c_uint8),
        ("frame_rate", ctypes.c_uint8),
        ("exposure_time", ctypes.c_float),
        ("exposure_gain", ctypes.c_float),
        ("auto_exposure", ctypes.c_uint8),
        ("brightness", ctypes.c_float),
        ("contrast", ctypes.c_float),
        ("gamma_dark", ctypes.c_float),
        ("hue", ctypes.c_float),
        ("saturation", ctypes.c_float),
        ("sharpness", ctypes.c_uint8),
        ("auto_white_balance", ctypes.c_uint8),
        ("white_balance", ctypes.c_float),
        ("decimation", ctypes.c_uint8),
        ("hardware_model", ctypes.c_uint8),
    ]

    def as_dict(self) -> dict[str, int | float]:
        return {name: getattr(self, name) for name, _ in self._fields_}


ImageCallback = Callable[[ImageSample], None]
ImuCallback = Callable[[ImuSample], None]
VioCallback = Callable[[VioSample], None]


_C_IMAGE_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_void_p,
)
_C_IMU_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_uint64,
    ctypes.c_void_p,
)
_C_VIO_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_uint64,
    ctypes.c_void_p,
)


class Insight9Native:
    """Thin Python owner for the Insight9 native SDK process-global state."""

    def __init__(self, library_path: str | os.PathLike[str] | None = None) -> None:
        self.library_path = find_library(library_path)
        self.lib = ctypes.CDLL(str(self.library_path))
        self._bind_functions()
        self._initialized = False
        self._started = False
        self._callbacks: list[object] = []

    def _bind_functions(self) -> None:
        self.lib.insight9_receive_init.argtypes = []
        self.lib.insight9_receive_init.restype = ctypes.c_int
        self.lib.insight9_receive_start.argtypes = []
        self.lib.insight9_receive_start.restype = ctypes.c_int
        self.lib.insight9_receive_stop.argtypes = []
        self.lib.insight9_receive_stop.restype = None
        self.lib.insight9_receive_cleanup.argtypes = []
        self.lib.insight9_receive_cleanup.restype = None
        self.lib.insight9_receive_get_video_dev.argtypes = [ctypes.c_int]
        self.lib.insight9_receive_get_video_dev.restype = ctypes.c_char_p

        self.lib.insight9_receive_register_image_callback.argtypes = [
            _C_IMAGE_CB,
            ctypes.c_void_p,
        ]
        self.lib.insight9_receive_register_image_callback.restype = None
        self.lib.insight9_receive_register_imu_callback.argtypes = [
            _C_IMU_CB,
            ctypes.c_void_p,
        ]
        self.lib.insight9_receive_register_imu_callback.restype = None
        self.lib.insight9_receive_register_vio_callback.argtypes = [
            _C_VIO_CB,
            ctypes.c_void_p,
        ]
        self.lib.insight9_receive_register_vio_callback.restype = None

        self.lib.insight9_receive_set_active_camera.argtypes = [ctypes.c_int]
        self.lib.insight9_receive_set_active_camera.restype = ctypes.c_int
        self.lib.insight9_receive_get_active_camera.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.lib.insight9_receive_get_active_camera.restype = ctypes.c_int
        self.lib.insight9_receive_get_camera_params_for.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(CameraParams),
        ]
        self.lib.insight9_receive_get_camera_params_for.restype = ctypes.c_int
        self.lib.insight9_receive_set_camera_params_for.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(CameraParams),
        ]
        self.lib.insight9_receive_set_camera_params_for.restype = ctypes.c_int

    def init(self) -> None:
        if self._initialized:
            return
        if self.lib.insight9_receive_init() != 0:
            raise RuntimeError(
                "Insight9 SDK init failed. Check UVC/HID permissions and that the camera "
                "is in native/UVC mode."
            )
        self._initialized = True

    def register_callbacks(
        self,
        image_callback: ImageCallback | None = None,
        imu_callback: ImuCallback | None = None,
        vio_callback: VioCallback | None = None,
    ) -> None:
        if image_callback is not None:
            c_cb = _C_IMAGE_CB(self._make_image_callback(image_callback))
            self._callbacks.append(c_cb)
            self.lib.insight9_receive_register_image_callback(c_cb, None)
        if imu_callback is not None:
            c_cb = _C_IMU_CB(self._make_imu_callback(imu_callback))
            self._callbacks.append(c_cb)
            self.lib.insight9_receive_register_imu_callback(c_cb, None)
        if vio_callback is not None:
            c_cb = _C_VIO_CB(self._make_vio_callback(vio_callback))
            self._callbacks.append(c_cb)
            self.lib.insight9_receive_register_vio_callback(c_cb, None)

    def start(
        self,
        image_callback: ImageCallback | None = None,
        imu_callback: ImuCallback | None = None,
        vio_callback: VioCallback | None = None,
    ) -> None:
        self.init()
        self.register_callbacks(image_callback, imu_callback, vio_callback)
        if self.lib.insight9_receive_start() != 0:
            raise RuntimeError("Insight9 SDK start failed.")
        self._started = True

    def stop(self) -> None:
        if self._started:
            self.lib.insight9_receive_stop()
            self._started = False

    def close(self) -> None:
        self.stop()
        if self._initialized:
            self.lib.insight9_receive_cleanup()
            self._initialized = False
        self._callbacks.clear()

    def __enter__(self) -> "Insight9Native":
        self.init()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def get_video_devices(self) -> dict[int, str]:
        self.init()
        devices: dict[int, str] = {}
        for cam_id in range(3):
            raw = self.lib.insight9_receive_get_video_dev(cam_id)
            if raw:
                devices[cam_id] = raw.decode()
        return devices

    def get_active_camera(self) -> int:
        self.init()
        cam_id = ctypes.c_int()
        if self.lib.insight9_receive_get_active_camera(ctypes.byref(cam_id)) != 0:
            raise RuntimeError("Failed to get active camera.")
        return int(cam_id.value)

    def set_active_camera(self, cam_id: int) -> None:
        self.init()
        if self.lib.insight9_receive_set_active_camera(cam_id) != 0:
            raise RuntimeError(f"Failed to set active camera to {cam_id}.")

    def get_camera_params(self, cam_id: int) -> CameraParams:
        self.init()
        params = CameraParams()
        if self.lib.insight9_receive_get_camera_params_for(cam_id, ctypes.byref(params)) != 0:
            raise RuntimeError(f"Failed to get camera params for cam_id={cam_id}.")
        return params

    def set_camera_params(self, cam_id: int, params: CameraParams) -> None:
        self.init()
        if self.lib.insight9_receive_set_camera_params_for(cam_id, ctypes.byref(params)) != 0:
            raise RuntimeError(f"Failed to set camera params for cam_id={cam_id}.")

    @staticmethod
    def _make_image_callback(callback: ImageCallback):
        def _callback(cam_id, data, size, width, height, fmt, timestamp, right_timestamp, userdata):
            payload = ctypes.string_at(data, size)
            callback(
                ImageSample(
                    cam_id=int(cam_id),
                    data=payload,
                    width=int(width),
                    height=int(height),
                    format=int(fmt),
                    timestamp_us=int(timestamp),
                    right_timestamp_us=int(right_timestamp),
                    host_time_ns=time.time_ns(),
                )
            )

        return _callback

    @staticmethod
    def _make_imu_callback(callback: ImuCallback):
        def _callback(ax, ay, az, gx, gy, gz, timestamp, userdata):
            callback(
                ImuSample(
                    ax=float(ax),
                    ay=float(ay),
                    az=float(az),
                    gx=float(gx),
                    gy=float(gy),
                    gz=float(gz),
                    timestamp_us=int(timestamp),
                    host_time_ns=time.time_ns(),
                )
            )

        return _callback

    @staticmethod
    def _make_vio_callback(callback: VioCallback):
        def _callback(px, py, pz, qx, qy, qz, qw, timestamp, userdata):
            callback(
                VioSample(
                    px=float(px),
                    py=float(py),
                    pz=float(pz),
                    qx=float(qx),
                    qy=float(qy),
                    qz=float(qz),
                    qw=float(qw),
                    timestamp_us=int(timestamp),
                    host_time_ns=time.time_ns(),
                )
            )

        return _callback


def find_library(explicit_path: str | os.PathLike[str] | None = None) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if path.exists():
            return path
        raise FileNotFoundError(f"Insight9 SDK library not found: {path}")

    candidates: list[Path] = []
    env_library = os.environ.get("INSIGHT9_SDK_LIBRARY")
    if env_library:
        candidates.append(Path(env_library).expanduser())

    env_dir = os.environ.get("INSIGHT9_SDK_DIR")
    if env_dir:
        root = Path(env_dir).expanduser()
        candidates.extend(
            [
                root / "Linux-SDK" / "build" / "libinsight9.so",
                root / "Linux-SDK" / "libinsight9.so",
                root / "libinsight9.so",
            ]
        )

    repo_root = Path(__file__).resolve().parents[1]
    home = Path.home()
    candidates.extend(
        [
            repo_root / "libinsight9.so",
            repo_root / "third_party" / "insight-view" / "Insight-View-Linux" / "lib" / "libinsight9.so",
            repo_root / "third_party" / "insight-sdk" / "Linux-SDK" / "libinsight9.so",
            repo_root / "third_party" / "insight-sdk" / "Linux-SDK" / "build" / "libinsight9.so",
            home / "code" / "insight-view" / "Insight-View-Linux" / "lib" / "libinsight9.so",
            home / "code" / "insight-sdk" / "Linux-SDK" / "libinsight9.so",
            home / "code" / "insight-sdk" / "Linux-SDK" / "build" / "libinsight9.so",
            home / "insight-view" / "Insight-View-Linux" / "lib" / "libinsight9.so",
            home / "insight-sdk" / "Linux-SDK" / "build" / "libinsight9.so",
            Path("/usr/local/lib/libinsight9.so"),
            Path("/usr/lib/libinsight9.so"),
            Path("/usr/lib/x86_64-linux-gnu/libinsight9.so"),
        ]
    )

    for candidate in candidates:
        path = candidate.expanduser()
        if path.exists():
            return path.resolve()

    raise FileNotFoundError(
        "Could not find libinsight9.so. Fix one of these ways:\n"
        "  1) pass --library /path/to/libinsight9.so\n"
        "  2) export INSIGHT9_SDK_LIBRARY=/path/to/libinsight9.so\n"
        "  3) clone insight-view to ~/code/insight-view or third_party/insight-view"
    )
