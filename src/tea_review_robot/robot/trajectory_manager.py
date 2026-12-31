"""双模式拖拽示教轨迹录制、命名管理、操作绑定/解绑与回放引擎。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import json
import threading
import time

from tea_review_robot.config.models import (
    ArmId,
    EndEffectorType,
    OperationSlot,
    StepType,
    Trajectory,
    TrajectoryMode,
    TrajectoryStep,
)
from tea_review_robot.robot.arm_driver import DualArmManager


class TrajectoryManager:
    """管理所有已命名轨迹、拖拽录制会话、业务操作绑定与轨迹执行。"""

    GLOBAL_KEY = "global"

    def __init__(
        self,
        arm_manager: DualArmManager,
        trajectories_path: Path,
        bindings_path: Path,
    ):
        self.arm_manager = arm_manager
        self.trajectories_path = Path(trajectories_path)
        self.bindings_path = Path(bindings_path)
        self._lock = threading.RLock()

        # name -> Trajectory
        self.trajectories: Dict[str, Trajectory] = {}
        # sample_id (or "global") -> { OperationSlot.value: trajectory_name }
        self.bindings: Dict[str, Dict[str, str]] = {}

        # 连续录制状态
        self._rec_thread: Optional[threading.Thread] = None
        self._rec_stop_event = threading.Event()
        self._rec_active = False
        self._rec_arm_id: Optional[ArmId] = None
        self._rec_steps: List[TrajectoryStep] = []
        self._rec_sample_rate_hz: float = 20.0

        self.load()

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------
    def load(self) -> None:
        with self._lock:
            if self.trajectories_path.exists():
                try:
                    raw = json.loads(self.trajectories_path.read_text(encoding="utf-8"))
                    self.trajectories = {
                        name: Trajectory.from_dict(item) for name, item in raw.items()
                    }
                except Exception:
                    self.trajectories = {}
            if self.bindings_path.exists():
                try:
                    self.bindings = json.loads(self.bindings_path.read_text(encoding="utf-8"))
                except Exception:
                    self.bindings = {}

    def save(self) -> None:
        with self._lock:
            self.trajectories_path.parent.mkdir(parents=True, exist_ok=True)
            self.trajectories_path.write_text(
                json.dumps(
                    {name: traj.to_dict() for name, traj in self.trajectories.items()},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            self.bindings_path.write_text(
                json.dumps(self.bindings, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    # ------------------------------------------------------------------
    # 轨迹 CRUD
    # ------------------------------------------------------------------
    def list_trajectories(self, arm_id: Optional[ArmId] = None) -> List[Trajectory]:
        with self._lock:
            items = list(self.trajectories.values())
            if arm_id is not None:
                items = [t for t in items if t.arm_id == arm_id.value]
            return sorted(items, key=lambda t: t.name)

    def get_trajectory(self, name: str) -> Optional[Trajectory]:
        with self._lock:
            return self.trajectories.get(name)

    def save_trajectory(self, traj: Trajectory) -> Tuple[bool, str]:
        name = traj.name.strip()
        if not name:
            return False, "轨迹名称不能为空"
        if not traj.steps:
            return False, "轨迹不包含任何步骤，无法保存"
        traj.name = name
        traj.updated_at = time.time()
        with self._lock:
            self.trajectories[name] = traj
            self.save()
        return True, f"已保存轨迹「{name}」（{len(traj.steps)} 步，{traj.arm_id}）"

    def delete_trajectory(self, name: str) -> Tuple[bool, str]:
        with self._lock:
            if name not in self.trajectories:
                return False, f"轨迹「{name}」不存在"
            del self.trajectories[name]
            # 自动清理指向该轨迹的绑定
            for scope_map in self.bindings.values():
                for slot_k in [k for k, v in scope_map.items() if v == name]:
                    del scope_map[slot_k]
            self.save()
        return True, f"已删除轨迹「{name}」并清理相关绑定"

    def rename_trajectory(self, old_name: str, new_name: str) -> Tuple[bool, str]:
        new_name = new_name.strip()
        if not new_name:
            return False, "新名称不能为空"
        with self._lock:
            if old_name not in self.trajectories:
                return False, f"轨迹「{old_name}」不存在"
            if new_name in self.trajectories and new_name != old_name:
                return False, f"轨迹「{new_name}」已存在"
            traj = self.trajectories.pop(old_name)
            traj.name = new_name
            traj.updated_at = time.time()
            self.trajectories[new_name] = traj
            for scope_map in self.bindings.values():
                for slot_k, bound_name in list(scope_map.items()):
                    if bound_name == old_name:
                        scope_map[slot_k] = new_name
            self.save()
        return True, f"已重命名「{old_name}」->「{new_name}」"

    def update_trajectory_arm_speed(self, name: str, new_speed: int) -> Tuple[bool, str]:
        """批量更新已保存轨迹中所有关节路点 (JOINT_MOVE) 的机械臂运动速度百分比 (1~100)。"""
        spd = max(1, min(100, int(new_speed)))
        with self._lock:
            traj = self.trajectories.get(name)
            if traj is None:
                return False, f"轨迹「{name}」不存在"
            updated = 0
            for step in traj.steps:
                if step.step_type == StepType.JOINT_MOVE.value:
                    step.speed = spd
                    updated += 1
            if updated == 0:
                return False, f"轨迹「{name}」不包含可调速的关节路点（连续采样轨迹请通过采样率控制）"
            traj.updated_at = time.time()
            self.save()
        return True, f"已将轨迹「{name}」的 {updated} 个路点机械臂速度调整为 {spd}%"

    # ------------------------------------------------------------------
    # 初始位置快速设置
    # ------------------------------------------------------------------
    def record_home_position(
        self,
        arm_id: ArmId,
        gripper_speed: int = 50,
        gripper_force: int = 40,
    ) -> Tuple[bool, str]:
        drv = self.arm_manager.get_arm(arm_id)
        ok, joints = drv.get_joint_degrees()
        if not ok or len(joints) != arm_id.dof:
            return False, f"读取 {arm_id.display_name} 当前关节角失败，请确认已连接"

        ee_note = "（未检测到末端，仅记录关节角）"
        grip_pos = None
        hand_pos = None
        if drv.end_effector == EndEffectorType.OYMOTION_ROHAND:
            h_ok, h_pose = drv.get_hand_pose()
            if h_ok:
                hand_pos = h_pose
                ee_note = f" | 初始灵巧手姿态: {h_pose}"
        elif drv.end_effector == EndEffectorType.ZHIXING_GRIPPER:
            g_ok, g_pos = drv.get_gripper_position()
            if g_ok:
                grip_pos = g_pos
                ee_note = f" | 初始夹爪开合度: {g_pos}"

        steps = [
            TrajectoryStep(
                step_type=StepType.JOINT_MOVE.value,
                joints=joints,
                speed=self.arm_manager.arm_cfg.default_speed,
                note="初始位置",
                gripper_pos=grip_pos,
                gripper_speed=gripper_speed,
                gripper_force=gripper_force,
                hand_pos=hand_pos,
            )
        ]

        traj_name = f"__HOME_{arm_id.value.upper()}__"
        traj = Trajectory(
            name=traj_name,
            arm_id=arm_id.value,
            dof=arm_id.dof,
            mode=TrajectoryMode.WAYPOINT.value,
            steps=steps,
            description=f"{arm_id.display_name} 初始位置（含末端）",
        )
        self.save_trajectory(traj)
        slot = OperationSlot.ARM1_HOME if arm_id == ArmId.ARM1_RM65 else OperationSlot.ARM2_HOME
        self.bind_operation(slot, traj_name, sample_id=self.GLOBAL_KEY)
        return True, f"已设置 {arm_id.display_name} 初始位置: {joints}{ee_note}"

    def clear_home_position(self, arm_id: ArmId) -> Tuple[bool, str]:
        slot = OperationSlot.ARM1_HOME if arm_id == ArmId.ARM1_RM65 else OperationSlot.ARM2_HOME
        self.unbind_operation(slot, sample_id=self.GLOBAL_KEY)
        return True, f"已清除 {arm_id.display_name} 初始位置设置（将保持原位置不动）"

    def has_home_position(self, arm_id: ArmId) -> bool:
        slot = OperationSlot.ARM1_HOME if arm_id == ArmId.ARM1_RM65 else OperationSlot.ARM2_HOME
        return self.resolve_binding(slot, self.GLOBAL_KEY) is not None

    # ------------------------------------------------------------------
    # 连续轨迹拖拽录制
    # ------------------------------------------------------------------
    @property
    def is_continuous_recording(self) -> bool:
        return self._rec_active

    def start_continuous_recording(
        self, arm_id: ArmId, sample_rate_hz: float = 20.0
    ) -> Tuple[bool, str]:
        with self._lock:
            if self._rec_active:
                return False, "当前已有正在进行的连续录制"
            drv = self.arm_manager.get_arm(arm_id)
            if not drv.is_connected:
                return False, f"{arm_id.display_name} 未连接"
            if not drv.is_drag_teaching:
                ok, msg = drv.start_drag_teach()
                if not ok:
                    return False, msg

            self._rec_arm_id = arm_id
            self._rec_sample_rate_hz = max(5.0, min(50.0, float(sample_rate_hz)))
            self._rec_steps = []
            self._rec_stop_event.clear()
            self._rec_active = True

            self._rec_thread = threading.Thread(
                target=self._continuous_record_loop, daemon=True
            )
            self._rec_thread.start()
            return True, f"开始连续采样录制 {arm_id.display_name}（{self._rec_sample_rate_hz:.0f}Hz）"

    def _continuous_record_loop(self) -> None:
        assert self._rec_arm_id is not None
        drv = self.arm_manager.get_arm(self._rec_arm_id)
        interval = 1.0 / self._rec_sample_rate_hz
        last_joints: Optional[List[float]] = None

        while not self._rec_stop_event.is_set():
            t0 = time.monotonic()
            ok, joints = drv.get_joint_degrees()
            if ok and len(joints) == self._rec_arm_id.dof:
                # 仅在发生有效位移或首点时记录，避免静止时冗余堆积
                if last_joints is None or any(abs(a - b) > 0.08 for a, b in zip(joints, last_joints)):
                    with self._lock:
                        self._rec_steps.append(
                            TrajectoryStep(
                                step_type=StepType.JOINT_CANFD.value,
                                joints=joints,
                                duration=interval,
                            )
                        )
                    last_joints = joints
            elapsed = time.monotonic() - t0
            remain = interval - elapsed
            if remain > 0:
                self._rec_stop_event.wait(remain)

    def get_recording_stats(self) -> Tuple[int, int]:
        """返回当前连续录制的总步数与其中包含的夹爪动作数。"""
        with self._lock:
            total = len(self._rec_steps)
            grip_cnt = sum(
                1
                for s in self._rec_steps
                if s.step_type
                in (
                    StepType.GRIPPER_PICK.value,
                    StepType.GRIPPER_RELEASE.value,
                    StepType.GRIPPER_POS.value,
                    StepType.HAND_POSE.value,
                )
            )
            return total, grip_cnt

    def insert_recording_step(self, step: TrajectoryStep) -> Tuple[bool, str]:
        """在连续录制过程中插入知行夹爪动作或等待节点。"""
        with self._lock:
            if not self._rec_active:
                return False, "当前未处于连续录制状态"
            self._rec_steps.append(step)
            return True, f"已插入动作节点: {step.step_type} (当前共 {len(self._rec_steps)} 步)"

    def stop_continuous_recording(
        self, name: str, description: str = ""
    ) -> Tuple[bool, str, Optional[Trajectory]]:
        with self._lock:
            if not self._rec_active or self._rec_arm_id is None:
                return False, "当前未处于连续录制状态", None
            self._rec_stop_event.set()
            arm_id = self._rec_arm_id
            rate = self._rec_sample_rate_hz
        if self._rec_thread is not None:
            self._rec_thread.join(timeout=2.0)

        drv = self.arm_manager.get_arm(arm_id)
        drv.stop_drag_teach()

        with self._lock:
            self._rec_active = False
            steps = list(self._rec_steps)
            self._rec_steps = []
            self._rec_arm_id = None

        if not steps:
            return False, "未采集到有效轨迹点", None

        traj = Trajectory(
            name=name.strip(),
            arm_id=arm_id.value,
            dof=arm_id.dof,
            mode=TrajectoryMode.CONTINUOUS.value,
            sample_rate_hz=rate,
            steps=steps,
            description=description,
        )
        ok, msg = self.save_trajectory(traj)
        return ok, msg, traj if ok else None

    # ------------------------------------------------------------------
    # 操作与路径绑定 / 解绑
    # ------------------------------------------------------------------
    def bind_operation(
        self, slot: OperationSlot, trajectory_name: str, sample_id: str = GLOBAL_KEY
    ) -> Tuple[bool, str]:
        with self._lock:
            traj = self.trajectories.get(trajectory_name)
            if traj is None:
                return False, f"轨迹「{trajectory_name}」不存在"
            if traj.arm_id != slot.arm_id.value:
                return (
                    False,
                    f"绑定失败：{slot.display_name} 属于 {slot.arm_id.display_name}，"
                    f"但轨迹「{trajectory_name}」属于 {traj.arm_id}",
                )
            scope = self.GLOBAL_KEY if not slot.is_per_sample else (sample_id or self.GLOBAL_KEY)
            self.bindings.setdefault(scope, {})[slot.value] = trajectory_name
            self.save()
        return True, f"已绑定 [{scope}] {slot.display_name} -> 「{trajectory_name}」"

    def unbind_operation(
        self, slot: OperationSlot, sample_id: str = GLOBAL_KEY
    ) -> Tuple[bool, str]:
        with self._lock:
            scope = self.GLOBAL_KEY if not slot.is_per_sample else (sample_id or self.GLOBAL_KEY)
            if scope in self.bindings and slot.value in self.bindings[scope]:
                del self.bindings[scope][slot.value]
                self.save()
                return True, f"已解绑 [{scope}] {slot.display_name}"
        return True, f"[{scope}] {slot.display_name} 当前未绑定"

    def get_direct_binding(self, slot: OperationSlot, sample_id: str = GLOBAL_KEY) -> Optional[str]:
        with self._lock:
            scope = self.GLOBAL_KEY if not slot.is_per_sample else (sample_id or self.GLOBAL_KEY)
            name = self.bindings.get(scope, {}).get(slot.value)
            if name and name in self.trajectories:
                return name
            return None

    def resolve_binding(self, slot: OperationSlot, sample_id: str = GLOBAL_KEY) -> Optional[Trajectory]:
        """优先取茶样专属绑定，若无则回退到全局通用绑定。"""
        with self._lock:
            if slot.is_per_sample and sample_id:
                name = self.bindings.get(sample_id, {}).get(slot.value)
                if name and name in self.trajectories:
                    return self.trajectories[name]
            name = self.bindings.get(self.GLOBAL_KEY, {}).get(slot.value)
            if name and name in self.trajectories:
                return self.trajectories[name]
            return None

    # ------------------------------------------------------------------
    # 轨迹执行引擎
    # ------------------------------------------------------------------
    def execute_operation(
        self,
        slot: OperationSlot,
        sample_id: str = GLOBAL_KEY,
        stop_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, str]:
        # 特殊安全规则：回初始位时若未设置则保持原位置不动
        if slot in (OperationSlot.ARM1_HOME, OperationSlot.ARM2_HOME):
            traj = self.resolve_binding(slot, self.GLOBAL_KEY)
            if traj is None:
                msg = f"{slot.display_name} 未设置，保持原位置不动"
                if progress_cb:
                    progress_cb(msg)
                return True, msg
            return self.execute_trajectory(traj.name, stop_event=stop_event, progress_cb=progress_cb)

        traj = self.resolve_binding(slot, sample_id)
        if traj is None:
            # 识码路径允许为空（若与投茶合并或无需额外移动）
            if slot == OperationSlot.ARM1_SCAN:
                msg = f"[{sample_id}] 未绑定独立识码路径，保持当前位直接识码"
                if progress_cb:
                    progress_cb(msg)
                return True, msg
            return False, f"茶样 [{sample_id}] 尚未绑定操作「{slot.display_name}」的路径"

        return self.execute_trajectory(traj.name, stop_event=stop_event, progress_cb=progress_cb)

    def execute_trajectory(
        self,
        name: str,
        stop_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, str]:
        traj = self.get_trajectory(name)
        if traj is None:
            return False, f"轨迹「{name}」不存在"

        arm_id = ArmId(traj.arm_id)
        drv = self.arm_manager.get_arm(arm_id)
        if not drv.is_connected:
            return False, f"{arm_id.display_name} 未连接，无法执行轨迹「{name}」"

        if drv.is_drag_teaching:
            drv.stop_drag_teach()

        if progress_cb:
            progress_cb(f"开始执行轨迹「{name}」（{len(traj.steps)} 步）")

        moved_to_start = False
        default_speed = self.arm_manager.arm_cfg.default_speed

        for idx, step in enumerate(traj.steps):
            if stop_event is not None and stop_event.is_set():
                drv.stop_motion()
                return False, f"轨迹「{name}」已被急停/中止"

            st = step.step_type
            if st == StepType.JOINT_MOVE.value:
                # 1) 先等待机械臂完全运动到位
                ok, msg = drv.move_j(step.joints, speed=step.speed or default_speed, block=True)
                moved_to_start = True
                # 2) 若该一体化路点带有灵巧手姿态或夹爪开合度，再严格阻塞等待末端彻底到位
                if ok and step.hand_pos is not None:
                    if stop_event is not None and stop_event.is_set():
                        drv.stop_motion()
                        return False, f"轨迹「{name}」已被急停/中止"
                    ok, msg = drv.set_hand_pose(
                        positions=step.hand_pos,
                        speed=step.gripper_speed or 50,
                        force=step.gripper_force or 50,
                        block=True,
                        stop_event=stop_event,
                    )
                elif ok and step.gripper_pos is not None:
                    if stop_event is not None and stop_event.is_set():
                        drv.stop_motion()
                        return False, f"轨迹「{name}」已被急停/中止"
                    ok, msg = drv.gripper_set_position(
                        position=step.gripper_pos,
                        speed=step.gripper_speed or 50,
                        force=step.gripper_force or 40,
                        block=True,
                        stop_event=stop_event,
                    )
            elif st == StepType.JOINT_CANFD.value:
                if not moved_to_start:
                    # 连续轨迹首点先用 MoveJ 安全平滑到位
                    ok, msg = drv.move_j(step.joints, speed=default_speed, block=True)
                    moved_to_start = True
                else:
                    ok, msg = drv.move_j_canfd(step.joints, follow=False)
                    dt = step.duration if step.duration > 0 else (1.0 / max(5.0, traj.sample_rate_hz))
                    if stop_event is not None:
                        if stop_event.wait(dt):
                            drv.stop_motion()
                            return False, f"轨迹「{name}」已被急停/中止"
                    else:
                        time.sleep(dt)
            elif st == StepType.GRIPPER_PICK.value:
                ok, msg = drv.gripper_pick(
                    speed=step.speed or self.arm_manager.arm_cfg.gripper_speed,
                    force=step.force or self.arm_manager.arm_cfg.gripper_force,
                    block=True,
                    stop_event=stop_event,
                )
            elif st == StepType.GRIPPER_RELEASE.value:
                ok, msg = drv.gripper_release(
                    speed=step.speed or self.arm_manager.arm_cfg.gripper_speed,
                    block=True,
                    stop_event=stop_event,
                )
            elif st == StepType.GRIPPER_POS.value:
                ok, msg = drv.gripper_set_position(
                    position=step.position,
                    speed=step.speed or 50,
                    force=step.force or 40,
                    block=True,
                    stop_event=stop_event,
                )
            elif st == StepType.HAND_POSE.value:
                ok, msg = drv.set_hand_pose(
                    positions=step.hand_pos or [0, 0, 0, 0, 0, 0],
                    speed=step.speed or 50,
                    force=step.force or 50,
                    block=True,
                    stop_event=stop_event,
                )
            elif st == StepType.WAIT.value:
                wait_s = max(0.0, float(step.duration))
                if stop_event is not None:
                    if stop_event.wait(wait_s):
                        return False, f"轨迹「{name}」在等待步骤被中止"
                else:
                    time.sleep(wait_s)
                ok, msg = True, f"等待 {wait_s:.1f}s 完成"
            else:
                ok, msg = False, f"未知步骤类型: {st}"

            if not ok:
                return False, f"轨迹「{name}」第 {idx + 1} 步失败: {msg}"

        if progress_cb:
            progress_cb(f"轨迹「{name}」执行完成")
        return True, f"轨迹「{name}」执行完成"
