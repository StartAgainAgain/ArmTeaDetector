"""3 路 Intel RealSense D405 摄像头采集管理（pyrealsense2 + 序列号绑定 + 曝光/白平衡锁定 + Mock 演示源）。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import threading
import time
import cv2
import numpy as np

from tea_review_robot.config.models import CameraRole
from tea_review_robot.config.settings import CameraConfig


def list_connected_d405_devices() -> List[Dict[str, str]]:
    """枚举当前接入工控机的 RealSense 设备序列号列表。"""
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


def _generate_mock_frame(role: CameraRole, width: int, height: int, sample_hint: str = "R") -> np.ndarray:
    """生成用于无实机调试的高质量演示帧（支持 OpenCV 干茶与茶汤真实算法测试）。"""
    img = np.full((height, width, 3), (235, 238, 236), dtype=np.uint8)
    ts = time.strftime("%H:%M:%S")

    if role == CameraRole.RAW:
        # 白色评茶盘背景 + 精制珠茶颗粒（深墨绿色紧结圆粒 + 少量碎片）
        cv2.rectangle(img, (40, 40), (width - 40, height - 40), (245, 246, 244), -1)
        cv2.rectangle(img, (40, 40), (width - 40, height - 40), (180, 185, 180), 2)
        rng = np.random.default_rng(42 if sample_hint == "R" else (101 if sample_hint == "A" else 202))
        # 完整珠茶颗粒
        for _ in range(55):
            cx = int(rng.integers(75, width - 75))
            cy = int(rng.integers(75, height - 75))
            rx = int(rng.integers(9, 15))
            ry = int(rng.integers(8, 14))
            angle = int(rng.integers(0, 180))
            color = (int(rng.integers(32, 48)), int(rng.integers(62, 85)), int(rng.integers(38, 55)))
            cv2.ellipse(img, (cx, cy), (rx, ry), angle, 0, 360, color, -1)
        # 少量碎末（生产样 A 稍多，模拟"略碎"）
        frag_cnt = 28 if sample_hint == "A" else 8
        for _ in range(frag_cnt):
            cx = int(rng.integers(75, width - 75))
            cy = int(rng.integers(75, height - 75))
            r = int(rng.integers(3, 6))
            color = (38, 72, 45)
            cv2.circle(img, (cx, cy), r, color, -1)
        cv2.putText(img, f"[MOCK D405 RAW] Sample:{sample_hint} {ts}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 90, 50), 2)

    elif role == CameraRole.WRIST:
        # 腕部识码相机画面（模拟俯视杯口标签）
        img[:] = (45, 50, 56)
        cv2.rectangle(img, (width // 2 - 120, height // 2 - 90), (width // 2 + 120, height // 2 + 90), (230, 232, 230), -1)
        cv2.rectangle(img, (width // 2 - 120, height // 2 - 90), (width // 2 + 120, height // 2 + 90), (100, 180, 120), 2)
        cv2.putText(img, f"CUP CODE: {sample_hint}", (width // 2 - 95, height // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 30, 35), 2)
        cv2.putText(img, f"[MOCK D405 WRIST] {ts}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 190), 2)

    elif role == CameraRole.BREW:
        # 俯拍直筒白瓷杯 + 黄绿色茶汤
        img[:] = (210, 214, 212)
        cx, cy = width // 2, height // 2
        outer_r = min(width, height) // 3
        inner_r = int(outer_r * 0.84)
        # 白瓷杯沿
        cv2.circle(img, (cx, cy), outer_r, (248, 250, 250), -1)
        cv2.circle(img, (cx, cy), outer_r, (180, 184, 184), 3)
        # 茶汤颜色（BGR：根据 sample_hint 微调明暗/黄绿）
        if sample_hint == "B":
            soup_bgr = (68, 175, 192)   # 略深偏黄
        elif sample_hint == "A":
            soup_bgr = (92, 196, 205)   # 接近参照
        else:
            soup_bgr = (98, 202, 208)   # 成交样 R 黄绿明亮
        cv2.circle(img, (cx, cy), inner_r, soup_bgr, -1)
        # 模拟少量杯底沉叶
        cv2.ellipse(img, (cx - 18, cy + 12), (22, 11), 35, 0, 360, (48, 95, 62), -1)
        cv2.ellipse(img, (cx + 24, cy - 16), (18, 9), -20, 0, 360, (52, 102, 68), -1)
        cv2.putText(img, f"[MOCK D405 BREW] Sample:{sample_hint} {ts}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 80, 50), 2)

    return img


class SingleD405Camera:
    """单路 RealSense D405 采集线程（支持真实 SDK 采图与 Mock 演示源）。"""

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
    def serial_number(self) -> str:
        if self.role == CameraRole.RAW:
            return self.cfg.raw_serial.strip()
        if self.role == CameraRole.WRIST:
            return self.cfg.wrist_serial.strip()
        return self.cfg.brew_serial.strip()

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

    def _apply_sensor_options(self, profile) -> None:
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

    def _run_loop(self) -> None:
        sn = self.serial_number
        if self.cfg.mock_mode or not sn:
            self._is_mock = True
            self._connected = True
            self._status_msg = "模拟模式" if self.cfg.mock_mode else "未绑定SN(模拟画面)"
            interval = 1.0 / max(5, min(30, self.cfg.fps))
            while not self._stop_event.is_set():
                frame = _generate_mock_frame(self.role, self.cfg.width, self.cfg.height, self._sample_hint)
                with self._lock:
                    self._latest_frame = frame
                self._stop_event.wait(interval)
            return

        # 真实 RealSense D405 采集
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
            self._apply_sensor_options(profile)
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


class CameraManager:
    """统一管理 3 路 RealSense D405 摄像头。"""

    def __init__(self, cam_cfg: CameraConfig):
        self.cam_cfg = cam_cfg
        self.cameras: Dict[CameraRole, SingleD405Camera] = {}
        self._build_cameras()

    def _build_cameras(self) -> None:
        self.stop_all()
        for role in CameraRole:
            self.cameras[role] = SingleD405Camera(role, self.cam_cfg)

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
        ok = cv2.imwrite(str(save_path), frame)
        if not ok:
            return False, f"保存图像失败: {save_path}", None
        return True, f"已保存图像: {save_path.name}", frame
