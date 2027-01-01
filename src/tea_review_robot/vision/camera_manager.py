"""6 路混合摄像头采集管理（4 路 USB 摄像头 + 2 路 RealSense D405 + Mock 演示源）。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import glob
import os
import sys
import threading
import time

if sys.platform.startswith("win"):
    # 禁用 Windows MSMF 硬件转码探测，防止回退 CAP_MSMF 时单路卡顿 15~30 秒
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import numpy as np

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

from tea_review_robot.config.models import CameraRole
from tea_review_robot.config.settings import CameraConfig

# Windows 下 DirectShow COM 初始化并发易竞争导致部分相机失败/慢开，用全局锁串行化打开阶段
_USB_OPEN_LOCK = threading.Lock()


def _probe_first_frame(cap: cv2.VideoCapture, retries: int = 3) -> Optional[np.ndarray]:
    """验证刚打开的相机确实能读出有效帧，避免接受 isOpened()==True 但 read() 永久报错的僵尸句柄。"""
    for _ in range(retries):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return frame
        time.sleep(0.05)
    return None


def _open_windows_usb_capture(
    src: int | str, width: int, height: int, fps: int
) -> Tuple[Optional[cv2.VideoCapture], Optional[np.ndarray]]:
    """Windows 下串行化并以 MJPG 参数一次性通过 CAP_DSHOW 打开 USB 摄像头。

    注意：严禁将 DirectShow 扫描出的索引回退给 CAP_MSMF，因为 Windows 下 DSHOW 与 MSMF
    的设备索引顺序不一致，且 MSMF FrameServer 允许共享打开已被占用的 D405/其它 USB 相机，
    会导致画面串台、交替闪烁。
    """
    mjpg = cv2.VideoWriter_fourcc(*"MJPG")
    params = [
        cv2.CAP_PROP_FOURCC, mjpg,
        cv2.CAP_PROP_FRAME_WIDTH, int(width),
        cv2.CAP_PROP_FRAME_HEIGHT, int(height),
        cv2.CAP_PROP_FPS, int(fps),
    ]
    with _USB_OPEN_LOCK:
        for attempt in range(3):
            for use_params in (True, False):
                cap = cv2.VideoCapture(src, cv2.CAP_DSHOW, params) if use_params else cv2.VideoCapture(src, cv2.CAP_DSHOW)
                if cap.isOpened():
                    if not use_params:
                        cap.set(cv2.CAP_PROP_FOURCC, mjpg)
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                        cap.set(cv2.CAP_PROP_FPS, int(fps))
                    frame = _probe_first_frame(cap, retries=3)
                    if frame is not None:
                        time.sleep(0.15)
                        return cap, frame
                cap.release()
            if attempt < 2:
                time.sleep(0.35)
    return None, None


def list_connected_d405_devices() -> List[Dict[str, str]]:
    """枚举当前接入工控机的 Intel RealSense D405 设备序列号列表。"""
    devices: List[Dict[str, str]] = []
    try:
        import pyrealsense2 as rs

        ctx = rs.context()
        for dev in ctx.query_devices():
            try:
                serial = dev.get_info(rs.camera_info.serial_number)
                name = dev.get_info(rs.camera_info.name)
                fw = dev.get_info(rs.camera_info.firmware_version)
                devices.append({"serial": serial, "name": name, "firmware": fw})
            except Exception:
                continue
    except Exception:
        pass
    return devices


def _list_windows_usb_cameras() -> List[Dict[str, str]]:
    """Windows 平台通过 DirectShow (pygrabber + CAP_DSHOW) 枚举普通 USB 摄像头并排除 RealSense 节点。"""
    devices: List[Dict[str, str]] = []
    dshow_names: List[str] = []
    try:
        from pygrabber.dshow_graph import FilterGraph  # type: ignore

        graph = FilterGraph()
        dshow_names = list(graph.get_input_devices() or [])
    except Exception:
        dshow_names = []

    if dshow_names:
        candidates = list(enumerate(dshow_names))
    else:
        candidates = [(idx, f"USB Camera #{idx}") for idx in range(16)]

    consecutive_miss = 0
    for idx, hw_name in candidates:
        lower_name = (hw_name or "").lower()
        if "realsense" in lower_name or "intel(r) realsense" in lower_name:
            continue

        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        params = [
            cv2.CAP_PROP_FOURCC, mjpg,
            cv2.CAP_PROP_FRAME_WIDTH, 640,
            cv2.CAP_PROP_FRAME_HEIGHT, 480,
            cv2.CAP_PROP_FPS, 15,
        ]
        with _USB_OPEN_LOCK:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW, params)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FOURCC, mjpg)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not cap.isOpened():
                cap.release()
                consecutive_miss += 1
                if not dshow_names and idx >= 4 and consecutive_miss >= 4:
                    break
                continue
            consecutive_miss = 0
            ok, frame = cap.read()
            cap.release()
        if ok and frame is not None and frame.size > 0:
            devices.append({"device": str(idx), "name": hw_name or f"USB Camera #{idx}"})
    return devices


def list_connected_usb_cameras() -> List[Dict[str, str]]:
    """枚举当前接入工控机的普通 USB 摄像头（自动过滤 RealSense 节点与无效元数据节点）。"""
    if sys.platform.startswith("win"):
        return _list_windows_usb_cameras()

    devices: List[Dict[str, str]] = []
    video_nodes = sorted(
        glob.glob("/dev/video*"),
        key=lambda p: int(p.replace("/dev/video", "")) if p.replace("/dev/video", "").isdigit() else 999,
    )
    for dev_path in video_nodes:
        vname = Path(dev_path).name
        sys_name_path = Path(f"/sys/class/video4linux/{vname}/name")
        hw_name = ""
        if sys_name_path.exists():
            try:
                hw_name = sys_name_path.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                hw_name = ""
        # 跳过 Intel RealSense 虚拟/深度/红外节点，避免与 D405 混在一起
        if "realsense" in hw_name.lower() or "intel(r) realsense" in hw_name.lower():
            continue

        cap = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None and frame.size > 0:
            devices.append({"device": dev_path, "name": hw_name or "USB Camera"})
    return devices


def _generate_mock_frame(role: CameraRole, width: int, height: int, sample_hint: str = "R") -> np.ndarray:
    """生成用于无实机调试的高质量演示帧（适配 6 路摄像头角色）。"""
    img = np.full((height, width, 3), (235, 238, 236), dtype=np.uint8)
    ts = time.strftime("%H:%M:%S")

    if role == CameraRole.RAW:
        cv2.rectangle(img, (40, 40), (width - 40, height - 40), (245, 246, 244), -1)
        cv2.rectangle(img, (40, 40), (width - 40, height - 40), (180, 185, 180), 2)
        rng = np.random.default_rng(42 if sample_hint == "R" else (101 if sample_hint == "A" else 202))
        for _ in range(55):
            cx = int(rng.integers(75, width - 75))
            cy = int(rng.integers(75, height - 75))
            rx = int(rng.integers(9, 15))
            ry = int(rng.integers(8, 14))
            angle = int(rng.integers(0, 180))
            color = (int(rng.integers(32, 48)), int(rng.integers(62, 85)), int(rng.integers(38, 55)))
            cv2.ellipse(img, (cx, cy), (rx, ry), angle, 0, 360, color, -1)
        frag_cnt = 28 if sample_hint == "A" else 8
        for _ in range(frag_cnt):
            cx = int(rng.integers(75, width - 75))
            cy = int(rng.integers(75, height - 75))
            r = int(rng.integers(3, 6))
            cv2.circle(img, (cx, cy), r, (38, 72, 45), -1)
        cv2.putText(img, f"[MOCK USB RAW] Sample:{sample_hint} {ts}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 90, 50), 2)

    elif role in (CameraRole.WRIST_RM65, CameraRole.WRIST_RM75):
        img[:] = (45, 50, 56)
        tag = "RM65 WRIST" if role == CameraRole.WRIST_RM65 else "RM75 WRIST"
        cv2.rectangle(img, (width // 2 - 120, height // 2 - 80), (width // 2 + 120, height // 2 + 80), (230, 232, 230), -1)
        cv2.rectangle(img, (width // 2 - 120, height // 2 - 80), (width // 2 + 120, height // 2 + 80), (100, 180, 120), 2)
        cv2.putText(img, f"{tag} · {sample_hint}", (width // 2 - 105, height // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 30, 35), 2)
        cv2.putText(img, f"[MOCK D405 {tag}] {ts}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 220, 190), 2)

    elif role in (CameraRole.BREW1, CameraRole.BREW2):
        img[:] = (210, 214, 212)
        cx, cy = width // 2, height // 2
        outer_r = min(width, height) // 3
        inner_r = int(outer_r * 0.84)
        cv2.circle(img, (cx, cy), outer_r, (248, 250, 250), -1)
        cv2.circle(img, (cx, cy), outer_r, (180, 184, 184), 3)
        if sample_hint == "B":
            soup_bgr = (68, 175, 192)
        elif sample_hint == "A":
            soup_bgr = (92, 196, 205)
        else:
            soup_bgr = (98, 202, 208)
        cv2.circle(img, (cx, cy), inner_r, soup_bgr, -1)
        cv2.ellipse(img, (cx - 18, cy + 12), (22, 11), 35, 0, 360, (48, 95, 62), -1)
        cv2.ellipse(img, (cx + 24, cy - 16), (18, 9), -20, 0, 360, (52, 102, 68), -1)
        cam_idx = "1" if role == CameraRole.BREW1 else "2"
        cv2.putText(img, f"[MOCK USB BREW-{cam_idx}] Sample:{sample_hint} {ts}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 80, 50), 2)

    elif role == CameraRole.OVERVIEW:
        img[:] = (30, 38, 48)
        cv2.rectangle(img, (30, 60), (width - 30, height - 40), (50, 65, 80), 2)
        cv2.putText(img, "01 RAW   |   02 RM65   |   03 RM75   |   04 BREW", (42, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 230, 200), 2)
        cv2.putText(img, f"[MOCK USB OVERVIEW] {ts}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 210, 240), 2)

    return img


class SingleCameraWorker:
    """单路摄像头采集线程：自动根据 CameraRole 选择 RealSense D405 (pyrealsense2) 或 USB (OpenCV V4L2)。"""

    def __init__(self, role: CameraRole, cfg: CameraConfig):
        self.role = role
        self.cfg = cfg
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._connected = False
        self._is_mock = cfg.mock_mode
        self._status_msg = "未启动"
        self._sample_hint = "R"

    @property
    def device_id(self) -> str:
        mapping = {
            CameraRole.RAW: self.cfg.raw_usb,
            CameraRole.BREW1: self.cfg.brew1_usb,
            CameraRole.BREW2: self.cfg.brew2_usb,
            CameraRole.OVERVIEW: self.cfg.overview_usb,
            CameraRole.WRIST_RM65: self.cfg.wrist_rm65_serial,
            CameraRole.WRIST_RM75: self.cfg.wrist_rm75_serial,
        }
        return (mapping[self.role] or "").strip()

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_mock(self) -> bool:
        return self._is_mock

    @property
    def status_message(self) -> str:
        return self._status_msg

    def set_sample_hint(self, sample_id: str) -> None:
        self._sample_hint = sample_id

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._connected = False

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def _apply_d405_options(self, profile) -> None:
        try:
            import pyrealsense2 as rs

            dev = profile.get_device()
            for sensor in dev.query_sensors():
                if sensor.supports(rs.option.enable_auto_exposure):
                    sensor.set_option(rs.option.enable_auto_exposure, 0.0 if self.cfg.lock_exposure else 1.0)
                    if self.cfg.lock_exposure and sensor.supports(rs.option.exposure):
                        sensor.set_option(rs.option.exposure, float(self.cfg.exposure_value))
                if sensor.supports(rs.option.enable_auto_white_balance):
                    sensor.set_option(rs.option.enable_auto_white_balance, 0.0 if self.cfg.lock_white_balance else 1.0)
                    if self.cfg.lock_white_balance and sensor.supports(rs.option.white_balance):
                        sensor.set_option(rs.option.white_balance, float(self.cfg.white_balance_value))
        except Exception:
            pass

    def _run_mock_loop(self, reason: str) -> None:
        self._is_mock = True
        self._connected = True
        self._status_msg = reason
        interval = 1.0 / max(5, min(30, self.cfg.fps))
        while not self._stop_event.is_set():
            frame = _generate_mock_frame(self.role, self.cfg.width, self.cfg.height, self._sample_hint)
            with self._lock:
                self._latest_frame = frame
            self._stop_event.wait(interval)

    def _run_d405_loop(self, sn: str) -> None:
        try:
            import pyrealsense2 as rs

            pipeline = rs.pipeline()
            rs_cfg = rs.config()
            rs_cfg.enable_device(sn)
            rs_cfg.enable_stream(
                rs.stream.color,
                int(self.cfg.width),
                int(self.cfg.height),
                rs.format.bgr8,
                int(self.cfg.fps),
            )
            profile = pipeline.start(rs_cfg)
            self._apply_d405_options(profile)
            self._is_mock = False
            self._connected = True
            self._status_msg = f"D405 已连接 (SN:{sn[-6:]})"

            try:
                while not self._stop_event.is_set():
                    try:
                        frames = pipeline.wait_for_frames(timeout_ms=1500)
                        color_frame = frames.get_color_frame()
                        if color_frame:
                            arr = np.asanyarray(color_frame.get_data())
                            with self._lock:
                                self._latest_frame = arr.copy()
                    except Exception:
                        self._status_msg = f"D405 取帧超时 (SN:{sn[-6:]})"
                        self._stop_event.wait(0.2)
            finally:
                try:
                    pipeline.stop()
                except Exception:
                    pass
                self._connected = False
        except Exception as exc:
            self._connected = False
            self._status_msg = f"D405 打开失败: {exc}"

    def _run_usb_loop(self, dev_str: str) -> None:
        is_win = sys.platform.startswith("win")
        if is_win and dev_str.startswith("/dev/"):
            self._connected = False
            self._status_msg = f"USB 相机需在 Windows 重新扫描绑定 ({dev_str})"
            return

        src = int(dev_str) if dev_str.isdigit() else dev_str
        if is_win:
            # Windows 下支持自动重连（带退避节流，未接相机时不刷屏也不占 CPU）
            backoff = 1.0
            while not self._stop_event.is_set():
                cap, first_frame = _open_windows_usb_capture(src, self.cfg.width, self.cfg.height, self.cfg.fps)
                if cap is None or first_frame is None:
                    self._connected = False
                    self._status_msg = f"USB 等待连接 ({dev_str})"
                    self._stop_event.wait(backoff)
                    backoff = min(5.0, backoff + 1.0)
                    continue
                backoff = 1.0

                with self._lock:
                    self._latest_frame = first_frame.copy()
                self._is_mock = False
                self._connected = True
                self._status_msg = f"USB 已连接 ({dev_str})"
                fail_cnt = 0

                try:
                    while not self._stop_event.is_set():
                        ok, frame = cap.read()
                        if ok and frame is not None and frame.size > 0:
                            fail_cnt = 0
                            with self._lock:
                                self._latest_frame = frame.copy()
                        else:
                            fail_cnt += 1
                            if fail_cnt >= 15:
                                self._status_msg = f"USB 断流重连中 ({dev_str})"
                                break
                            self._stop_event.wait(0.05)
                finally:
                    cap.release()
                    self._connected = False
                if not self._stop_event.is_set():
                    self._stop_event.wait(0.5)
            return

        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            self._connected = False
            self._status_msg = f"USB 相机打开失败 ({dev_str})"
            return
        # 启用 MJPG 以保障 4 路 USB 摄像头同开时不占满 USB 总线带宽
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cfg.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cfg.height))
        cap.set(cv2.CAP_PROP_FPS, int(self.cfg.fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._is_mock = False
        self._connected = True
        self._status_msg = f"USB 已连接 ({dev_str})"
        interval = 1.0 / max(5, min(30, self.cfg.fps))

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    with self._lock:
                        self._latest_frame = frame.copy()
                    self._stop_event.wait(interval * 0.5)
                else:
                    self._stop_event.wait(0.05)
        finally:
            cap.release()
            self._connected = False

    def _run_loop(self) -> None:
        dev_id = self.device_id
        if self.cfg.mock_mode:
            self._run_mock_loop("模拟模式")
            return
        if not dev_id:
            self._connected = False
            self._status_msg = "未绑定设备"
            return

        if self.role.is_d405:
            self._run_d405_loop(dev_id)
        else:
            self._run_usb_loop(dev_id)


class CameraManager:
    """统一管理 6 路摄像头（4 USB + 2 D405）。"""

    def __init__(self, cam_cfg: CameraConfig):
        self.cam_cfg = cam_cfg
        self.cameras: Dict[CameraRole, SingleCameraWorker] = {}
        self._build_cameras()

    def _build_cameras(self) -> None:
        self.stop_all()
        for role in CameraRole:
            self.cameras[role] = SingleCameraWorker(role, self.cam_cfg)

    def start_all(self) -> None:
        for cam in self.cameras.values():
            cam.start()

    def stop_all(self) -> None:
        for cam in self.cameras.values():
            cam.stop()

    def reconfigure(self, cam_cfg: CameraConfig) -> None:
        self.cam_cfg = cam_cfg
        self._build_cameras()
        self.start_all()

    def set_sample_hint(self, sample_id: str) -> None:
        for cam in self.cameras.values():
            cam.set_sample_hint(sample_id)

    def get_frame(self, role: CameraRole) -> Optional[np.ndarray]:
        return self.cameras[role].get_latest_frame()

    def get_status(self, role: CameraRole) -> Tuple[bool, str]:
        cam = self.cameras[role]
        return cam.is_connected, cam.status_message

    def capture_image(self, role: CameraRole, save_path: Path) -> Tuple[bool, str, Optional[np.ndarray]]:
        frame = self.get_frame(role)
        if frame is None:
            return False, f"{role.display_name} 当前无可用画面", None
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ext = save_path.suffix or ".png"
        ok_enc, buf = cv2.imencode(ext, frame)
        if not ok_enc:
            return False, f"图像编码失败: {save_path}", None
        try:
            save_path.write_bytes(buf.tobytes())
        except Exception as exc:
            return False, f"保存图像失败: {save_path} ({exc})", None
        return True, f"已保存图像: {save_path.name}", frame
