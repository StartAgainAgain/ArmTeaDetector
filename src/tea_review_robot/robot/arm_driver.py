"""睿尔曼 RM65 (6轴) / RM75 (7轴) 双臂及知行夹爪驱动层（Python SDK TCP 直连 + Mock 模式）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import math
import threading
import time

from tea_review_robot.config.models import ArmId, EndEffectorType
from tea_review_robot.config.settings import ArmConfig


class BaseArmDriver(ABC):
    """单台机械臂抽象控制接口（支持知行夹爪与傲意 RH-A001 灵巧手）。"""

    def __init__(
        self,
        arm_id: ArmId,
        ip: str,
        port: int = 8080,
        end_effector: EndEffectorType = EndEffectorType.ZHIXING_GRIPPER,
        rohand_slave_id: int = 2,
    ):
        self.arm_id = arm_id
        self.dof = arm_id.dof
        self.ip = ip
        self.port = port
        self.end_effector = end_effector
        self.rohand_slave_id = rohand_slave_id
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
    def get_joint_degrees(self, non_blocking: bool = False) -> Tuple[bool, List[float]]:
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
    def gripper_pick(
        self,
        speed: int = 50,
        force: int = 40,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def gripper_release(
        self,
        speed: int = 50,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        ...

    @abstractmethod
    def gripper_set_position(
        self,
        position: int = 500,
        speed: int = 50,
        force: int = 40,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        ...

    def get_gripper_position(self) -> Tuple[bool, int]:
        return False, 0

    def set_hand_pose(
        self,
        positions: List[int],
        speed: int = 50,
        force: int = 50,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        return False, "当前末端不是灵巧手"

    def get_hand_pose(self) -> Tuple[bool, List[int]]:
        return False, [0, 0, 0, 0, 0, 0]


class RealManArmDriver(BaseArmDriver):
    """基于睿尔曼官方 Python SDK (Robotic_Arm) 的 TCP 直连驱动，适配 RM65 (6轴) 与 RM75 (7轴) 及知行 Modbus RTU 夹爪。"""

    # 知行夹爪 (90D / CTAG2F90 系列) 标准 Modbus RTU 寄存器地址
    ZX_PORT = 1            # 机械臂末端接口板 RS485
    ZX_BAUDRATE = 115200
    ZX_SLAVE_ID = 1
    ZX_REG_INIT = 0x0100   # 写 1 使能/找零初始化
    ZX_REG_POS = 0x0103    # 目标位置 (0=闭合, 1000=最大张开)
    ZX_REG_SPEED = 0x0104  # 速度 (1~100)
    ZX_REG_FORCE = 0x0105  # 力度 (1~100)
    ZX_REG_TRIG = 0x0108   # 写 1 触发运动
    ZX_REG_STATUS = 0x0606 # 运行状态 (0=静止/到位, 非0=运动中)
    ZX_REG_CUR_POS = 0x060D # 实时位置反馈

    # 傲意灵巧手 (ROHand RH-A001) 标准 Modbus RTU 寄存器地址
    ROH_REG_PROTO = 1000       # 协议版本 (探测在线)
    ROH_REG_FORCE_BASE = 1115  # 6 通道力阈值 (1115~1120)
    ROH_REG_SPEED_BASE = 1125  # 6 通道速度 (1125~1130)
    ROH_REG_POS_TGT = 1135     # 6 通道目标位置 (1135~1140, 0~65535)
    ROH_REG_POS_CUR = 1145     # 6 通道当前位置反馈 (1145~1150, 0~65535)

    def __init__(
        self,
        arm_id: ArmId,
        ip: str,
        port: int = 8080,
        end_effector: EndEffectorType = EndEffectorType.ZHIXING_GRIPPER,
        rohand_slave_id: int = 2,
    ):
        super().__init__(arm_id, ip, port, end_effector=end_effector, rohand_slave_id=rohand_slave_id)
        self._arm = None
        self._handle = None
        self._zx_initialized = False
        self._roh_initialized = False
        self._last_gripper_pos = 1000
        self._last_hand_pose: List[int] = [0, 0, 0, 0, 0, 0]
        self._cached_joints: List[float] = []

    def connect(self) -> Tuple[bool, str]:
        with self._lock:
            try:
                from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
            except ImportError as exc:
                return False, f"未安装 Robotic-Arm SDK: {exc}"

            try:
                if self._arm is not None:
                    self.disconnect()
                # 首次连接失败时自动短暂重试 1 次，避免控制器刚释放旧 TCP 连接时偶发握手失败
                last_handle = None
                for attempt in range(2):
                    self._arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
                    last_handle = self._arm.rm_create_robot_arm(self.ip, self.port)
                    if last_handle is not None and getattr(last_handle, "id", -1) >= 0:
                        break
                    self._arm = None
                    if attempt == 0:
                        time.sleep(0.5)

                self._handle = last_handle
                if self._handle is None or getattr(self._handle, "id", -1) < 0:
                    self._connected = False
                    return False, f"{self.arm_id.display_name} 连接失败 ({self.ip}:{self.port})"
                self._connected = True
                # 按配置的末端类型自动开启 24V 供电 + RS485 Modbus RTU 并探测在线状态
                if self.end_effector == EndEffectorType.OYMOTION_ROHAND:
                    ee_note = self._setup_rohand_modbus()
                elif self.end_effector == EndEffectorType.ZHIXING_GRIPPER:
                    ee_note = self._setup_zhixing_modbus()
                else:
                    ee_note = "无末端执行器"
                return True, f"{self.arm_id.display_name} 已连接 ({self.ip}:{self.port}) | {ee_note}"
            except Exception as exc:
                self._connected = False
                return False, f"{self.arm_id.display_name} 连接异常: {exc}"

    def _setup_rohand_modbus(self) -> str:
        """配置末端 24V 电源与 Modbus RTU (port=1, 115200)，探测傲意 RH-A001 灵巧手在线状态。"""
        if self._arm is None:
            return "未初始化灵巧手"
        try:
            from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t

            self._arm.rm_set_tool_voltage(3)  # 3 = 24V
            self._arm.rm_set_modbus_mode(self.ZX_PORT, self.ZX_BAUDRATE, 2)
            p_ver = rm_peripheral_read_write_params_t(
                port=self.ZX_PORT, address=self.ROH_REG_PROTO, device=self.rohand_slave_id, num=1
            )
            ret, ver = self._arm.rm_read_holding_registers(p_ver)
            if ret == 0:
                self._roh_initialized = True
                # 同步读取当前 6 指实时位置
                ok_p, cur = self._read_rohand_pose_locked()
                if ok_p:
                    self._last_hand_pose = cur
                return f"傲意灵巧手 RH-A001 在线(ID={self.rohand_slave_id}, proto={ver & 0xFFFF})"
            self._roh_initialized = False
            return f"未检测到傲意灵巧手(ID={self.rohand_slave_id})"
        except Exception as exc:
            self._roh_initialized = False
            return f"灵巧手探测跳过({exc})"

    def _read_rohand_pose_locked(self) -> Tuple[bool, List[int]]:
        """在已持锁状态下读取傲意灵巧手 6 自由度当前位置（映射为 0~1000）。"""
        from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t

        poses: List[int] = []
        for idx in range(6):
            p = rm_peripheral_read_write_params_t(
                port=self.ZX_PORT, address=self.ROH_REG_POS_CUR + idx, device=self.rohand_slave_id, num=1
            )
            ret, raw = self._arm.rm_read_holding_registers(p)
            if ret != 0:
                return False, list(self._last_hand_pose)
            u16 = raw & 0xFFFF
            poses.append(max(0, min(1000, int(round(u16 * 1000.0 / 65535.0)))))
        return True, poses

    def get_hand_pose(self) -> Tuple[bool, List[int]]:
        with self._lock:
            if not self._connected or self._arm is None or not self._roh_initialized:
                return False, list(self._last_hand_pose)
            ok, poses = self._read_rohand_pose_locked()
            if ok:
                self._last_hand_pose = poses
                return True, poses
            return True, list(self._last_hand_pose)

    def set_hand_pose(
        self,
        positions: List[int],
        speed: int = 50,
        force: int = 50,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        """控制傲意 RH-A001 灵巧手 6 个自由度（范围 0=伸直 ~ 1000=弯曲），block=True 时等待全部手指到位/稳态。"""
        if len(positions) != 6:
            return False, f"灵巧手需要 6 个自由度位置，收到 {len(positions)} 个"
        with self._lock:
            if not self._connected or self._arm is None:
                return False, f"{self.arm_id.display_name} 未连接"
            try:
                from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t

                if not self._roh_initialized:
                    self._setup_rohand_modbus()
                    if not self._roh_initialized:
                        return False, f"{self.arm_id.display_name} 末端未检测到傲意灵巧手(ID={self.rohand_slave_id})"

                norm_pos = [max(0, min(1000, int(v))) for v in positions]
                raw_spd = max(1, min(65535, int(round(max(1, min(100, int(speed))) * 65535.0 / 100.0))))
                raw_frc = max(1, min(65535, int(round(max(1, min(100, int(force))) * 65535.0 / 100.0))))

                # 写入 6 通道速度、力阈值与目标位置
                for idx in range(6):
                    p_spd = rm_peripheral_read_write_params_t(
                        port=self.ZX_PORT, address=self.ROH_REG_SPEED_BASE + idx, device=self.rohand_slave_id, num=1
                    )
                    self._arm.rm_write_single_register(p_spd, raw_spd)
                    p_frc = rm_peripheral_read_write_params_t(
                        port=self.ZX_PORT, address=self.ROH_REG_FORCE_BASE + idx, device=self.rohand_slave_id, num=1
                    )
                    self._arm.rm_write_single_register(p_frc, raw_frc)

                for idx, val in enumerate(norm_pos):
                    raw_u16 = max(0, min(65535, int(round(val * 65535.0 / 1000.0))))
                    p_tgt = rm_peripheral_read_write_params_t(
                        port=self.ZX_PORT, address=self.ROH_REG_POS_TGT + idx, device=self.rohand_slave_id, num=1
                    )
                    ret = self._arm.rm_write_single_register(p_tgt, raw_u16)
                    if ret != 0:
                        return False, f"灵巧手写手指 {idx+1} 目标寄存器失败，错误码: {ret}"

                self._last_hand_pose = norm_pos

                if block:
                    # 轮询 6 通道实时位置反馈，直至全部到达目标或进入夹持稳态
                    t0 = time.monotonic()
                    last_fb: Optional[List[int]] = None
                    stable_ticks = 0
                    while time.monotonic() - t0 < 4.5:
                        if stop_event is not None and stop_event.is_set():
                            return False, "灵巧手等待被急停中止"
                        ok_fb, cur_fb = self._read_rohand_pose_locked()
                        if ok_fb and (time.monotonic() - t0) >= 0.30:
                            near_target = all(abs(a - b) <= 25 for a, b in zip(cur_fb, norm_pos))
                            if near_target:
                                self._last_hand_pose = cur_fb
                                break
                            if last_fb is not None and all(abs(a - b) <= 8 for a, b in zip(cur_fb, last_fb)):
                                stable_ticks += 1
                            else:
                                stable_ticks = 0
                            last_fb = cur_fb
                            if stable_ticks >= 3:
                                self._last_hand_pose = cur_fb
                                break
                        if stop_event is not None:
                            if stop_event.wait(0.08):
                                return False, "灵巧手等待被急停中止"
                        else:
                            time.sleep(0.08)

                return True, f"{self.arm_id.display_name} 傲意灵巧手已到位 -> {norm_pos}"
            except Exception as exc:
                return False, f"傲意灵巧手控制异常: {exc}"

    def _setup_zhixing_modbus(self) -> str:
        """配置末端 24V 电源与 Modbus RTU (port=1, 115200)，若检测到知行夹爪则自动确认使能。"""
        if self._arm is None:
            return "未初始化夹爪"
        try:
            from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t

            self._arm.rm_set_tool_voltage(3)  # 3 = 24V
            self._arm.rm_set_modbus_mode(self.ZX_PORT, self.ZX_BAUDRATE, 2)
            p_read = rm_peripheral_read_write_params_t(
                port=self.ZX_PORT, address=self.ZX_REG_INIT, device=self.ZX_SLAVE_ID, num=1
            )
            ret, val = self._arm.rm_read_holding_registers(p_read)
            if ret == 0:
                if val == 0:
                    self._arm.rm_write_single_register(p_read, 1)
                self._zx_initialized = True
                return "知行夹爪在线(Modbus RTU)"
            self._zx_initialized = False
            return "未检测到末端知行夹爪"
        except Exception as exc:
            self._zx_initialized = False
            return f"夹爪探测跳过({exc})"

    def _wait_zhixing_complete(
        self,
        prev_pos: int,
        target_pos: int,
        speed: int,
        stop_event: Optional[threading.Event] = None,
        timeout_s: float = 5.0,
    ) -> Tuple[bool, str]:
        """真正阻塞等待知行夹爪运动/夹紧完成：结合行程最短耗时 + 轮询 0x0606 状态与 0x060D 位置稳定。"""
        from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t

        delta = abs(target_pos - prev_pos)
        if delta <= 5:
            return True, "夹爪已在目标开合度"

        # 按行程比例和速度估算合理的最短等待，避免运动刚启动就误判静止
        spd_factor = max(0.25, min(1.0, speed / 100.0))
        min_wait_s = min(1.8, max(0.35, (delta / 1000.0) * (1.2 / spd_factor)))
        t0 = time.monotonic()

        p_stat = rm_peripheral_read_write_params_t(
            port=self.ZX_PORT, address=self.ZX_REG_STATUS, device=self.ZX_SLAVE_ID, num=1
        )
        p_pos = rm_peripheral_read_write_params_t(
            port=self.ZX_PORT, address=self.ZX_REG_CUR_POS, device=self.ZX_SLAVE_ID, num=1
        )

        last_fb: Optional[int] = None
        stable_ticks = 0

        while True:
            if stop_event is not None and stop_event.is_set():
                return False, "夹爪等待被急停中止"

            elapsed = time.monotonic() - t0
            if elapsed >= timeout_s:
                return True, f"夹爪等待超时({timeout_s:.1f}s)继续"

            ret_s, stat_val = self._arm.rm_read_holding_registers(p_stat)
            ret_p, fb_pos = self._arm.rm_read_holding_registers(p_pos)

            if elapsed >= min_wait_s:
                stat_idle = (ret_s == 0 and stat_val == 0)
                if ret_p == 0:
                    if last_fb is not None and abs(fb_pos - last_fb) <= 2:
                        stable_ticks += 1
                    else:
                        stable_ticks = 0
                    last_fb = fb_pos
                else:
                    stable_ticks += 1

                if stat_idle and stable_ticks >= 2:
                    # 额外留 0.12s 机械稳态余量再返回，确保拿放稳固
                    if stop_event is not None:
                        stop_event.wait(0.12)
                    else:
                        time.sleep(0.12)
                    return True, f"夹爪已到位({elapsed:.2f}s)"

            if stop_event is not None:
                if stop_event.wait(0.08):
                    return False, "夹爪等待被急停中止"
            else:
                time.sleep(0.08)

    def _zhixing_move(
        self,
        position: int,
        speed: int = 50,
        force: int = 40,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        """通过三代控制器 Modbus RTU 寄存器控制知行夹爪开合，block=True 时等待完全到位。"""
        with self._lock:
            if not self._connected or self._arm is None:
                return False, f"{self.arm_id.display_name} 未连接"
            try:
                from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t

                spd = speed if speed <= 100 else max(1, min(100, int(round(speed / 10.0))))
                frc = force if force <= 100 else max(1, min(100, int(round(force / 10.0))))
                pos = max(0, min(1000, int(position)))

                if not self._zx_initialized:
                    self._arm.rm_set_tool_voltage(3)
                    self._arm.rm_set_modbus_mode(self.ZX_PORT, self.ZX_BAUDRATE, 2)
                    p_init = rm_peripheral_read_write_params_t(
                        port=self.ZX_PORT, address=self.ZX_REG_INIT, device=self.ZX_SLAVE_ID, num=1
                    )
                    ret_i, val_i = self._arm.rm_read_holding_registers(p_init)
                    if ret_i != 0:
                        return False, f"{self.arm_id.display_name} 末端未检测到知行夹爪（Modbus 无应答）"
                    if val_i == 0:
                        self._arm.rm_write_single_register(p_init, 1)
                        time.sleep(1.0)
                    self._zx_initialized = True

                prev_pos = self._last_gripper_pos
                for addr, val in (
                    (self.ZX_REG_POS, pos),
                    (self.ZX_REG_SPEED, spd),
                    (self.ZX_REG_FORCE, frc),
                    (self.ZX_REG_TRIG, 1),
                ):
                    p = rm_peripheral_read_write_params_t(
                        port=self.ZX_PORT, address=addr, device=self.ZX_SLAVE_ID, num=1
                    )
                    ret = self._arm.rm_write_single_register(p, val)
                    if ret != 0:
                        return False, f"知行夹爪写寄存器 0x{addr:04X} 失败，错误码: {ret}"

                self._last_gripper_pos = pos
                if block:
                    ok_w, w_msg = self._wait_zhixing_complete(prev_pos, pos, spd, stop_event=stop_event)
                    if not ok_w:
                        return False, w_msg
                return True, f"{self.arm_id.display_name} 知行夹爪已到位 -> 位置:{pos}, 速度:{spd}%, 力度:{frc}%"
            except Exception as exc:
                return False, f"知行夹爪控制异常: {exc}"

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
            self._zx_initialized = False
            self._roh_initialized = False

    def _validate_joints(self, joints: List[float]) -> Optional[str]:
        if len(joints) != self.dof:
            return f"自由度不匹配：{self.arm_id.display_name} 需要 {self.dof} 轴，收到 {len(joints)} 轴"
        return None

    def get_joint_degrees(self, non_blocking: bool = False) -> Tuple[bool, List[float]]:
        if non_blocking:
            acquired = self._lock.acquire(blocking=False)
            if not acquired:
                return (len(self._cached_joints) == self.dof), list(self._cached_joints)
        else:
            self._lock.acquire()
        try:
            if not self._connected or self._arm is None:
                return False, []
            try:
                ret, joints = self._arm.rm_get_joint_degree()
                if ret == 0 and joints is not None:
                    res = [round(float(x), 3) for x in joints[: self.dof]]
                    self._cached_joints = res
                    return True, res
                return (len(self._cached_joints) == self.dof), list(self._cached_joints)
            except Exception:
                return (len(self._cached_joints) == self.dof), list(self._cached_joints)
        finally:
            self._lock.release()

    def _describe_controller_err(self) -> str:
        """读取控制器当前报错码并转成易懂提示。"""
        if self._arm is None:
            return ""
        try:
            ret, state = self._arm.rm_get_current_arm_state()
            if ret == 0 and isinstance(state, dict):
                err_info = state.get("err", {})
                errs = err_info.get("err", []) if isinstance(err_info, dict) else []
                if errs:
                    hints = []
                    for code in errs:
                        cs = str(code)
                        if cs == "4109":
                            hints.append("4109(碰撞保护，请检查是否压桌并点「清报错」)")
                        else:
                            hints.append(cs)
                    return "，控制器报错: " + ", ".join(hints)
        except Exception:
            pass
        return ""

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
                    self._cached_joints = [round(float(x), 3) for x in joints[: self.dof]]
                    return True, "MoveJ 完成"
                detail = self._describe_controller_err()
                return False, f"MoveJ 失败，错误码: {ret}{detail}"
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

    def gripper_pick(
        self,
        speed: int = 50,
        force: int = 40,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        """知行夹爪夹紧（目标位置 0）。"""
        return self._zhixing_move(position=0, speed=speed, force=force, block=block, stop_event=stop_event)

    def gripper_release(
        self,
        speed: int = 50,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        """知行夹爪松开（目标位置 1000）。"""
        return self._zhixing_move(position=1000, speed=speed, force=50, block=block, stop_event=stop_event)

    def gripper_set_position(
        self,
        position: int = 500,
        speed: int = 50,
        force: int = 40,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        """知行夹爪移动到指定开合度（0=全闭 ~ 1000=全开，速度 1~100，力度 1~100）。"""
        return self._zhixing_move(position=position, speed=speed, force=force, block=block, stop_event=stop_event)

    def get_gripper_position(self) -> Tuple[bool, int]:
        with self._lock:
            if not self._connected or self._arm is None or not self._zx_initialized:
                return False, self._last_gripper_pos
            try:
                from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t

                p = rm_peripheral_read_write_params_t(
                    port=self.ZX_PORT, address=self.ZX_REG_POS, device=self.ZX_SLAVE_ID, num=1
                )
                ret, val = self._arm.rm_read_holding_registers(p)
                if ret == 0:
                    pos = max(0, min(1000, int(val)))
                    self._last_gripper_pos = pos
                    return True, pos
            except Exception:
                pass
            return True, self._last_gripper_pos


class MockArmDriver(BaseArmDriver):
    """无实机时的模拟机械臂驱动，用于完整调试 UI、拖拽录制与双臂流程。"""

    def __init__(
        self,
        arm_id: ArmId,
        ip: str = "127.0.0.1",
        port: int = 8080,
        end_effector: EndEffectorType = EndEffectorType.ZHIXING_GRIPPER,
        rohand_slave_id: int = 2,
    ):
        super().__init__(arm_id, ip, port, end_effector=end_effector, rohand_slave_id=rohand_slave_id)
        self._joints: List[float] = [0.0] * self.dof
        self._gripper_pos: int = 1000  # 1000=张开, 0=闭合
        self._hand_pose: List[int] = [0, 0, 0, 0, 0, 0]
        self._drag_t0: float = 0.0

    def connect(self) -> Tuple[bool, str]:
        with self._lock:
            self._connected = True
            return True, f"[模拟] {self.arm_id.display_name} 已连接"

    def disconnect(self) -> None:
        with self._lock:
            self._connected = False
            self._drag_teaching = False

    def get_joint_degrees(self, non_blocking: bool = False) -> Tuple[bool, List[float]]:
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

    def gripper_pick(
        self,
        speed: int = 50,
        force: int = 40,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        if block:
            time.sleep(0.12)
        self._gripper_pos = 0
        return True, f"[模拟] {self.arm_id.display_name} 知行夹爪夹紧 (force={force})"

    def gripper_release(
        self,
        speed: int = 50,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        if block:
            time.sleep(0.12)
        self._gripper_pos = 1000
        return True, f"[模拟] {self.arm_id.display_name} 知行夹爪松开"

    def gripper_set_position(
        self,
        position: int = 500,
        speed: int = 50,
        force: int = 40,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        if block:
            time.sleep(0.1)
        self._gripper_pos = max(0, min(1000, int(position)))
        return True, f"[模拟] {self.arm_id.display_name} 知行夹爪位置 -> {self._gripper_pos} (速度:{speed}%, 力度:{force}%)"

    def get_gripper_position(self) -> Tuple[bool, int]:
        return self._connected, self._gripper_pos

    def set_hand_pose(
        self,
        positions: List[int],
        speed: int = 50,
        force: int = 50,
        block: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, str]:
        if len(positions) != 6:
            return False, "[模拟] 灵巧手需要 6 个自由度位置"
        if block:
            time.sleep(0.12)
        self._hand_pose = [max(0, min(1000, int(v))) for v in positions]
        return True, f"[模拟] {self.arm_id.display_name} 傲意灵巧手姿态 -> {self._hand_pose}"

    def get_hand_pose(self) -> Tuple[bool, List[int]]:
        return self._connected, list(self._hand_pose)


class DualArmManager:
    """统一管理 1 号臂 (RM65) 与 2 号臂 (RM75)。"""

    def __init__(self, arm_cfg: ArmConfig):
        self.arm_cfg = arm_cfg
        self.arms: Dict[ArmId, BaseArmDriver] = {}
        self._build_drivers()

    def _build_drivers(self) -> None:
        self.disconnect_all()
        ee1 = EndEffectorType(self.arm_cfg.arm1_end_effector)
        ee2 = EndEffectorType(self.arm_cfg.arm2_end_effector)
        cls = MockArmDriver if self.arm_cfg.mock_mode else RealManArmDriver
        self.arms[ArmId.ARM1_RM65] = cls(
            ArmId.ARM1_RM65,
            self.arm_cfg.arm1_ip,
            self.arm_cfg.arm1_port,
            end_effector=ee1,
            rohand_slave_id=self.arm_cfg.arm1_rohand_slave_id,
        )
        self.arms[ArmId.ARM2_RM75] = cls(
            ArmId.ARM2_RM75,
            self.arm_cfg.arm2_ip,
            self.arm_cfg.arm2_port,
            end_effector=ee2,
        )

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
