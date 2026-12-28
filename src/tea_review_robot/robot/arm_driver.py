"""睿尔曼 RM65 (6轴) / RM75 (7轴) 双臂及知行夹爪驱动层（Python SDK TCP 直连 + Mock 模式）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import math
import threading
import time

from tea_review_robot.config.models import ArmId
from tea_review_robot.config.settings import ArmConfig


class BaseArmDriver(ABC):
    """单台机械臂抽象控制接口。"""

    def __init__(self, arm_id: ArmId, ip: str, port: int = 8080):
        self.arm_id = arm_id
        self.dof = arm_id.dof
        self.ip = ip
        self.port = port
        self._lock = threading.RLock()
        self._connected = False
        self._drag_teaching = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_drag_teaching(self) -> bool:
        return self._drag_teaching

    @abstractmethod
    def connect(self) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    @abstractmethod
    def get_joint_degrees(self) -> Tuple[bool, List[float]]:
        ...

    @abstractmethod
    def move_j(self, joints: List[float], speed: int = 25, block: bool = True) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def move_j_canfd(self, joints: List[float], follow: bool = False) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def start_drag_teach(self) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def stop_drag_teach(self) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def stop_motion(self) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def clear_error(self) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def gripper_pick(self, speed: int = 500, force: int = 300, block: bool = True) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def gripper_release(self, speed: int = 500, block: bool = True) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def gripper_set_position(self, position: int = 500, block: bool = True) -> Tuple[bool, str]:
        ...


class RealManArmDriver(BaseArmDriver):
    """基于睿尔曼官方 Python SDK (Robotic_Arm) 的 TCP 直连驱动，适配 RM65 (6轴) 与 RM75 (7轴)。"""

    def __init__(self, arm_id: ArmId, ip: str, port: int = 8080):
        super().__init__(arm_id, ip, port)
        self._arm = None
        self._handle = None

    def connect(self) -> Tuple[bool, str]:
        with self._lock:
            try:
                from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
            except ImportError as exc:
                return False, f"未安装 Robotic-Arm SDK: {exc}"

            try:
                if self._arm is not None:
                    self.disconnect()
                self._arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
                self._handle = self._arm.rm_create_robot_arm(self.ip, self.port)
                if self._handle is None or getattr(self._handle, "id", -1) < 0:
                    self._connected = False
                    return False, f"{self.arm_id.display_name} 连接失败 ({self.ip}:{self.port})"
                self._connected = True
                return True, f"{self.arm_id.display_name} 已连接 ({self.ip}:{self.port}, handle={self._handle.id})"
            except Exception as exc:
                self._connected = False
                return False, f"{self.arm_id.display_name} 连接异常: {exc}"

    def disconnect(self) -> None:
        with self._lock:
            if self._arm is not None:
                try:
                    if self._drag_teaching:
                        self._arm.rm_stop_drag_teach()
                    self._arm.rm_delete_robot_arm()
                except Exception:
                    pass
            self._arm = None
            self._handle = None
            self._connected = False
            self._drag_teaching = False

    def _validate_joints(self, joints: List[float]) -> Optional[str]:
        if len(joints) != self.dof:
            return f"自由度不匹配：{self.arm_id.display_name} 需要 {self.dof} 轴，收到 {len(joints)} 轴"
        return None

    def get_joint_degrees(self) -> Tuple[bool, List[float]]:
        with self._lock:
            if not self._connected or self._arm is None:
                return False, []
            try:
                ret, joints = self._arm.rm_get_joint_degree()
                if ret == 0 and joints is not None:
                    return True, [round(float(x), 3) for x in joints[: self.dof]]
                return False, []
            except Exception:
                return False, []

    def move_j(self, joints: List[float], speed: int = 25, block: bool = True) -> Tuple[bool, str]:
        err = self._validate_joints(joints)
        if err:
            return False, err
        with self._lock:
            if not self._connected or self._arm is None:
                return False, f"{self.arm_id.display_name} 未连接"
            try:
                v = max(1, min(100, int(speed)))
                ret = self._arm.rm_movej(list(joints), v, 0, 0, 1 if block else 0)
                if ret == 0:
                    return True, "MoveJ 完成"
                return False, f"MoveJ 失败，错误码: {ret}"
            except Exception as exc:
                return False, f"MoveJ 异常: {exc}"

    def move_j_canfd(self, joints: List[float], follow: bool = False) -> Tuple[bool, str]:
        err = self._validate_joints(joints)
        if err:
            return False, err
        with self._lock:
            if not self._connected or self._arm is None:
                return False, f"{self.arm_id.display_name} 未连接"
            try:
                ret = self._arm.rm_movej_canfd(list(joints), follow)
                if ret == 0:
                    return True, "CANFD 成功"
                return False, f"CANFD 失败，错误码: {ret}"
            except Exception as exc:
                return False, f"CANFD 异常: {exc}"

    def start_drag_teach(self) -> Tuple[bool, str]:
        with self._lock:
            if not self._connected or self._arm is None:
                return False, f"{self.arm_id.display_name} 未连接"
            try:
                ret = self._arm.rm_start_drag_teach(0)
                if ret == 0:
                    self._drag_teaching = True
                    return True, f"{self.arm_id.display_name} 已开启拖动示教"
                return False, f"开启拖动示教失败，错误码: {ret}"
            except Exception as exc:
                return False, f"开启拖动示教异常: {exc}"

    def stop_drag_teach(self) -> Tuple[bool, str]:
        with self._lock:
            if not self._connected or self._arm is None:
                self._drag_teaching = False
                return False, f"{self.arm_id.display_name} 未连接"
            try:
                ret = self._arm.rm_stop_drag_teach()
                self._drag_teaching = False
                if ret == 0:
                    return True, f"{self.arm_id.display_name} 已关闭拖动示教"
                return False, f"关闭拖动示教失败，错误码: {ret}"
            except Exception as exc:
                self._drag_teaching = False
                return False, f"关闭拖动示教异常: {exc}"

    def stop_motion(self) -> Tuple[bool, str]:
        with self._lock:
            if not self._connected or self._arm is None:
                return True, "未连接，无需停止"
            try:
                ret = self._arm.rm_set_arm_stop()
                if ret == 0:
                    return True, f"{self.arm_id.display_name} 已急停"
                return False, f"急停指令返回错误码: {ret}"
            except Exception as exc:
                return False, f"急停异常: {exc}"

    def clear_error(self) -> Tuple[bool, str]:
        with self._lock:
            if not self._connected or self._arm is None:
                return False, f"{self.arm_id.display_name} 未连接"
            try:
                ret = self._arm.rm_clear_system_err()
                if ret == 0:
                    return True, f"{self.arm_id.display_name} 已清除报错"
                return False, f"清除报错失败，错误码: {ret}"
            except Exception as exc:
                return False, f"清除报错异常: {exc}"

    def gripper_pick(self, speed: int = 500, force: int = 300, block: bool = True) -> Tuple[bool, str]:
        with self._lock:
            if not self._connected or self._arm is None:
                return False, f"{self.arm_id.display_name} 未连接"
            try:
                s = max(1, min(1000, int(speed)))
                f = max(50, min(1000, int(force)))
                ret = self._arm.rm_set_gripper_pick(s, f, block, 10)
                if ret == 0:
                    return True, "知行夹爪夹紧完成"
                return False, f"夹爪夹紧失败，错误码: {ret}"
            except Exception as exc:
                return False, f"夹爪夹紧异常: {exc}"

    def gripper_release(self, speed: int = 500, block: bool = True) -> Tuple[bool, str]:
        with self._lock:
            if not self._connected or self._arm is None:
                return False, f"{self.arm_id.display_name} 未连接"
            try:
                s = max(1, min(1000, int(speed)))
                ret = self._arm.rm_set_gripper_release(s, block, 10)
                if ret == 0:
                    return True, "知行夹爪松开完成"
                return False, f"夹爪松开失败，错误码: {ret}"
            except Exception as exc:
                return False, f"夹爪松开异常: {exc}"

    def gripper_set_position(self, position: int = 500, block: bool = True) -> Tuple[bool, str]:
        with self._lock:
            if not self._connected or self._arm is None:
                return False, f"{self.arm_id.display_name} 未连接"
            try:
                pos = max(0, min(1000, int(position)))
                ret = self._arm.rm_set_gripper_position(pos, block, 10)
                if ret == 0:
                    return True, f"知行夹爪移动至 {pos}"
                return False, f"夹爪位置设置失败，错误码: {ret}"
            except Exception as exc:
                return False, f"夹爪位置设置异常: {exc}"


class MockArmDriver(BaseArmDriver):
    """无实机时的模拟机械臂驱动，用于完整调试 UI、拖拽录制与双臂流程。"""

    def __init__(self, arm_id: ArmId, ip: str = "127.0.0.1", port: int = 8080):
        super().__init__(arm_id, ip, port)
        self._joints: List[float] = [0.0] * self.dof
        self._gripper_pos: int = 1000  # 1000=张开, 0=闭合
        self._drag_t0: float = 0.0

    def connect(self) -> Tuple[bool, str]:
        with self._lock:
            self._connected = True
            return True, f"[模拟] {self.arm_id.display_name} 已连接"

    def disconnect(self) -> None:
        with self._lock:
            self._connected = False
            self._drag_teaching = False

    def get_joint_degrees(self) -> Tuple[bool, List[float]]:
        with self._lock:
            if not self._connected:
                return False, []
            if self._drag_teaching:
                # 模拟拖动过程中的缓慢平滑变化，便于测试连续录制与路点录制
                dt = time.time() - self._drag_t0
                simulated = [
                    round(self._joints[i] + 15.0 * math.sin(dt * 0.8 + i * 0.7), 3)
                    for i in range(self.dof)
                ]
                return True, simulated
            return True, list(self._joints)

    def move_j(self, joints: List[float], speed: int = 25, block: bool = True) -> Tuple[bool, str]:
        if len(joints) != self.dof:
            return False, f"[模拟] 自由度不匹配：需要 {self.dof} 轴，收到 {len(joints)} 轴"
        with self._lock:
            if not self._connected:
                return False, f"[模拟] {self.arm_id.display_name} 未连接"
            if block:
                time.sleep(0.18)
            self._joints = [round(float(x), 3) for x in joints]
            return True, f"[模拟] MoveJ 完成 -> {self._joints}"

    def move_j_canfd(self, joints: List[float], follow: bool = False) -> Tuple[bool, str]:
        if len(joints) != self.dof:
            return False, f"[模拟] 自由度不匹配：需要 {self.dof} 轴"
        with self._lock:
            if not self._connected:
                return False, f"[模拟] {self.arm_id.display_name} 未连接"
            self._joints = [round(float(x), 3) for x in joints]
            return True, "[模拟] CANFD 完成"

    def start_drag_teach(self) -> Tuple[bool, str]:
        with self._lock:
            if not self._connected:
                return False, f"[模拟] {self.arm_id.display_name} 未连接"
            self._drag_teaching = True
            self._drag_t0 = time.time()
            return True, f"[模拟] {self.arm_id.display_name} 已开启拖动示教"

    def stop_drag_teach(self) -> Tuple[bool, str]:
        with self._lock:
            if self._drag_teaching:
                ok, cur = self.get_joint_degrees()
                if ok:
                    self._joints = cur
            self._drag_teaching = False
            return True, f"[模拟] {self.arm_id.display_name} 已关闭拖动示教"

    def stop_motion(self) -> Tuple[bool, str]:
        with self._lock:
            self._drag_teaching = False
            return True, f"[模拟] {self.arm_id.display_name} 已急停"

    def clear_error(self) -> Tuple[bool, str]:
        return True, f"[模拟] {self.arm_id.display_name} 已清除报错"

    def gripper_pick(self, speed: int = 500, force: int = 300, block: bool = True) -> Tuple[bool, str]:
        if block:
            time.sleep(0.12)
        self._gripper_pos = 100
        return True, f"[模拟] {self.arm_id.display_name} 知行夹爪夹紧 (force={force})"

    def gripper_release(self, speed: int = 500, block: bool = True) -> Tuple[bool, str]:
        if block:
            time.sleep(0.12)
        self._gripper_pos = 1000
        return True, f"[模拟] {self.arm_id.display_name} 知行夹爪松开"

    def gripper_set_position(self, position: int = 500, block: bool = True) -> Tuple[bool, str]:
        if block:
            time.sleep(0.1)
        self._gripper_pos = max(0, min(1000, int(position)))
        return True, f"[模拟] {self.arm_id.display_name} 知行夹爪位置 -> {self._gripper_pos}"


class DualArmManager:
    """统一管理 1 号臂 (RM65) 与 2 号臂 (RM75)。"""

    def __init__(self, arm_cfg: ArmConfig):
        self.arm_cfg = arm_cfg
        self.arms: Dict[ArmId, BaseArmDriver] = {}
        self._build_drivers()

    def _build_drivers(self) -> None:
        self.disconnect_all()
        if self.arm_cfg.mock_mode:
            self.arms[ArmId.ARM1_RM65] = MockArmDriver(ArmId.ARM1_RM65, self.arm_cfg.arm1_ip, self.arm_cfg.arm1_port)
            self.arms[ArmId.ARM2_RM75] = MockArmDriver(ArmId.ARM2_RM75, self.arm_cfg.arm2_ip, self.arm_cfg.arm2_port)
        else:
            self.arms[ArmId.ARM1_RM65] = RealManArmDriver(ArmId.ARM1_RM65, self.arm_cfg.arm1_ip, self.arm_cfg.arm1_port)
            self.arms[ArmId.ARM2_RM75] = RealManArmDriver(ArmId.ARM2_RM75, self.arm_cfg.arm2_ip, self.arm_cfg.arm2_port)

    def reconfigure(self, arm_cfg: ArmConfig) -> None:
        self.arm_cfg = arm_cfg
        self._build_drivers()

    def get_arm(self, arm_id: ArmId) -> BaseArmDriver:
        return self.arms[arm_id]

    def connect_all(self) -> Dict[ArmId, Tuple[bool, str]]:
        return {arm_id: drv.connect() for arm_id, drv in self.arms.items()}

    def disconnect_all(self) -> None:
        for drv in self.arms.values():
            drv.disconnect()

    def emergency_stop_all(self) -> Dict[ArmId, Tuple[bool, str]]:
        return {arm_id: drv.stop_motion() for arm_id, drv in self.arms.items()}

    def clear_all_errors(self) -> Dict[ArmId, Tuple[bool, str]]:
        return {arm_id: drv.clear_error() for arm_id, drv in self.arms.items()}
