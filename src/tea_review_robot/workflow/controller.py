"""严格对应 UML 流程图的业务状态机控制器（双臂互锁、倒计时、视觉采图与 AI 审评调度）。"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import threading
import time

from qtpy.QtCore import QObject, Signal

from tea_review_robot.ai.deepseek_reviewer import DeepSeekReviewer
from tea_review_robot.config.models import (
    ArmId,
    CameraRole,
    OperationSlot,
    StepType,
    TeaSampleRecord,
    Trajectory,
    TrajectoryMode,
    TrajectoryStep,
)
from tea_review_robot.config.settings import ConfigManager, SampleDef
from tea_review_robot.robot.arm_driver import DualArmManager
from tea_review_robot.robot.trajectory_manager import TrajectoryManager
from tea_review_robot.vision.barcode_scanner import BarcodeScanner
from tea_review_robot.vision.camera_manager import CameraManager
from tea_review_robot.vision.tea_analyzer import analyze_dry_tea, analyze_tea_soup
from tea_review_robot.vision.water_flow_detector import WaterFlowDetector
from tea_review_robot.vision.yolo_detector import TeaYoloARDetector


class WorkflowStage(str, Enum):
    IDLE = "idle"
    ASK_RAW_CAPTURE = "ask_raw_capture"
    CONFIRM_RAW_IMAGE = "confirm_raw_image"
    ASK_FEED_TEA = "ask_feed_tea"
    ARM1_RUNNING = "arm1_running"
    ARM2_WATER_RUNNING = "arm2_water_running"
    WAIT_WATER = "wait_water"
    ARM2_STEEP_RUNNING = "arm2_steep_running"
    WAIT_STEEP = "wait_steep"
    ARM2_OBSERVE_RUNNING = "arm2_observe_running"
    ASK_BREW_CAPTURE = "ask_brew_capture"
    CONFIRM_BREW_IMAGE = "confirm_brew_image"
    AI_ANALYZING = "ai_analyzing"
    COMPLETED = "completed"

    @property
    def display_name(self) -> str:
        names = {
            WorkflowStage.IDLE: "就绪 / 选择茶样",
            WorkflowStage.ASK_RAW_CAPTURE: "1. 是否拍摄原茶？",
            WorkflowStage.CONFIRM_RAW_IMAGE: "2. 原茶图像确认（确认 / 重拍）",
            WorkflowStage.ASK_FEED_TEA: "3. 是否投茶？",
            WorkflowStage.ARM1_RUNNING: "4. 双臂回初始位 / 机械臂1 (RM65) 识码 / 投茶 / 放交界处",
            WorkflowStage.ARM2_WATER_RUNNING: "5. 机械臂2 (RM75) 放至热水器 / 机械臂1 (RM65) 点击取水",
            WorkflowStage.WAIT_WATER: "6. 等待取水结束",
            WorkflowStage.ARM2_STEEP_RUNNING: "7. 机械臂2 (RM75) 移杯至静泡区",
            WorkflowStage.WAIT_STEEP: "8. 静泡计时中",
            WorkflowStage.ARM2_OBSERVE_RUNNING: "9. 机械臂2 (RM75) 移杯至观察区",
            WorkflowStage.ASK_BREW_CAPTURE: "10. 是否拍摄泡好的茶？",
            WorkflowStage.CONFIRM_BREW_IMAGE: "11. 成品图像确认（确认 / 重拍）",
            WorkflowStage.AI_ANALYZING: "12. AI (DeepSeek) 智能审评分析中...",
            WorkflowStage.COMPLETED: "13. 当前茶样审评完成",
        }
        return names[self]

    @property
    def step_index(self) -> int:
        order = [
            WorkflowStage.IDLE,
            WorkflowStage.ASK_RAW_CAPTURE,
            WorkflowStage.CONFIRM_RAW_IMAGE,
            WorkflowStage.ASK_FEED_TEA,
            WorkflowStage.ARM1_RUNNING,
            WorkflowStage.ARM2_WATER_RUNNING,
            WorkflowStage.WAIT_WATER,
            WorkflowStage.ARM2_STEEP_RUNNING,
            WorkflowStage.WAIT_STEEP,
            WorkflowStage.ARM2_OBSERVE_RUNNING,
            WorkflowStage.ASK_BREW_CAPTURE,
            WorkflowStage.CONFIRM_BREW_IMAGE,
            WorkflowStage.AI_ANALYZING,
            WorkflowStage.COMPLETED,
        ]
        return order.index(self)


class WorkflowController(QObject):
    """主业务调度器，通过 Qt 信号同步驱动控制 UI 与显示 UI。"""

    stage_changed = Signal(str, str)            # (stage_value, stage_display_name)
    sample_changed = Signal(str)                # sample_id
    records_updated = Signal()                  # 茶样记录集合变更（更新对照表/显示大屏）
    countdown_updated = Signal(str, int, int)   # (label, remaining_seconds, total_seconds)
    raw_image_updated = Signal(str, str)        # (raw_path, annotated_path)
    brew_image_updated = Signal(str, str)       # (brew_path, annotated_path)
    barcode_detected = Signal(str)              # 最新识别到的二维码/条形码
    log_message = Signal(str)                   # 带时间戳运行日志
    error_occurred = Signal(str)                # 错误告警

    def __init__(
        self,
        config_mgr: ConfigManager,
        arm_mgr: DualArmManager,
        traj_mgr: TrajectoryManager,
        cam_mgr: CameraManager,
        scanner: BarcodeScanner,
        reviewer: DeepSeekReviewer,
    ):
        super().__init__()
        self.config_mgr = config_mgr
        self.arm_mgr = arm_mgr
        self.traj_mgr = traj_mgr
        self.cam_mgr = cam_mgr
        self.scanner = scanner
        self.reviewer = reviewer
        self.yolo_detector = TeaYoloARDetector(config_mgr.config.vision_ai)
        self.water_detector = WaterFlowDetector(config_mgr.config.vision_ai)

        self.round_no: int = 1
        self.stage: WorkflowStage = WorkflowStage.IDLE
        self.records: Dict[str, TeaSampleRecord] = {}
        self.current_sample_id: str = ""

        self._stop_event = threading.Event()
        self._skip_wait_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._busy = False

        self._init_round_records()

    # ------------------------------------------------------------------
    # 日志与状态辅助
    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_message.emit(f"[{ts}] {msg}")

    def _set_stage(self, stage: WorkflowStage) -> None:
        self.stage = stage
        rec = self.current_record
        if rec is not None:
            rec.status = stage.display_name
        self.stage_changed.emit(stage.value, stage.display_name)
        self.records_updated.emit()

    def _init_round_records(self) -> None:
        self.records.clear()
        for sdef in self.config_mgr.config.samples:
            self.records[sdef.sample_id] = TeaSampleRecord(
                sample_id=sdef.sample_id,
                label=sdef.label,
                is_reference=sdef.is_reference,
                round_no=self.round_no,
                water_wait_target_s=self.config_mgr.config.timer.water_wait_seconds,
                steep_target_s=self.config_mgr.config.timer.steep_wait_seconds,
            )
        if self.config_mgr.config.samples:
            self.current_sample_id = self.config_mgr.config.samples[0].sample_id
            self.cam_mgr.set_sample_hint(self.current_sample_id)

    @property
    def current_record(self) -> Optional[TeaSampleRecord]:
        return self.records.get(self.current_sample_id)

    def get_reference_record(self) -> Optional[TeaSampleRecord]:
        for rec in self.records.values():
            if rec.is_reference:
                return rec
        return None

    def select_sample(self, sample_id: str) -> bool:
        if self._busy:
            self.error_occurred.emit("当前正在执行机械臂/计时任务，请先等待完成或点击急停")
            return False
        if sample_id not in self.records:
            return False
        self.current_sample_id = sample_id
        self.cam_mgr.set_sample_hint(sample_id)
        self._log(f"已选择检测茶样：{sample_id}（{self.records[sample_id].label}）")
        self.sample_changed.emit(sample_id)
        self._set_stage(WorkflowStage.ASK_RAW_CAPTURE)
        return True

    def add_custom_sample(self, sample_id: str, label: str) -> Tuple[bool, str]:
        sid = sample_id.strip()
        if not sid:
            return False, "茶样编号不能为空"
        if sid in self.records:
            return False, f"茶样「{sid}」已存在"
        sdef = SampleDef(sample_id=sid, label=label.strip() or f"茶样 {sid}", is_reference=False)
        self.config_mgr.config.samples.append(sdef)
        self.config_mgr.save()
        self.records[sid] = TeaSampleRecord(
            sample_id=sid,
            label=sdef.label,
            is_reference=False,
            round_no=self.round_no,
            water_wait_target_s=self.config_mgr.config.timer.water_wait_seconds,
            steep_target_s=self.config_mgr.config.timer.steep_wait_seconds,
        )
        self.records_updated.emit()
        self._log(f"新增茶样：{sid}（{sdef.label}）")
        return True, f"已新增茶样 {sid}"

    def remove_sample(self, sample_id: str) -> Tuple[bool, str]:
        if self._busy:
            return False, "当前正在执行机械臂/计时任务，无法删除茶样"
        sid = sample_id.strip()
        rec = self.records.get(sid)
        if rec is None:
            return False, f"茶样「{sid}」不存在"
        if rec.is_reference:
            return False, f"茶样「{sid}」为成交参照样，不可删除"
        if len(self.records) <= 1:
            return False, "至少需保留 1 个茶样，无法删除"

        self.config_mgr.config.samples = [
            s for s in self.config_mgr.config.samples if s.sample_id != sid
        ]
        self.config_mgr.save()
        del self.records[sid]

        if sid in self.traj_mgr.bindings:
            del self.traj_mgr.bindings[sid]
            self.traj_mgr.save()

        if self.current_sample_id == sid:
            next_sid = next(iter(self.records.keys()))
            self.current_sample_id = next_sid
            self.cam_mgr.set_sample_hint(next_sid)
            self.sample_changed.emit(next_sid)
            self._set_stage(WorkflowStage.IDLE)
        else:
            self.records_updated.emit()

        self._log(f"已删除茶样：{sid}（{rec.label}）")
        return True, f"已删除茶样 {sid}"

    def start_new_round(self) -> None:
        if self._busy:
            self.error_occurred.emit("任务执行中，无法开启新一轮")
            return
        self._save_round_snapshot()
        self.round_no += 1
        self._init_round_records()
        self._log(f"已开启第 {self.round_no} 轮复做，历史轮次已归档")
        self.sample_changed.emit(self.current_sample_id)
        self._set_stage(WorkflowStage.IDLE)

    def save_manual_review(
        self,
        sample_id: str,
        aroma: str,
        taste: str,
        disposition: str,
        comment: str,
    ) -> Tuple[bool, str]:
        """保存评茶员人工复核意见（状态变为已评审）并立即同步至大屏与本地档案。"""
        rec = self.records.get(sample_id)
        if rec is None:
            return False, f"未找到茶样 {sample_id}"
        rec.manual_reviewed = True
        rec.manual_aroma = aroma.strip()
        rec.manual_taste = taste.strip()
        rec.manual_disposition = "" if disposition == "沿用AI建议" else disposition.strip()
        rec.manual_comment = comment.strip()
        rec.timestamps["manual_reviewed"] = time.time()
        self._save_round_snapshot()
        self._log(
            f"[{sample_id}] 人工评审已保存（已评审"
            + (f" · {rec.manual_disposition}" if rec.manual_disposition else "")
            + "）"
        )
        self.records_updated.emit()
        return True, f"已保存茶样 [{sample_id}] 的人工评审意见"

    def clear_manual_review(self, sample_id: str) -> Tuple[bool, str]:
        """清除人工评审记录，恢复为「待评审」。"""
        rec = self.records.get(sample_id)
        if rec is None:
            return False, f"未找到茶样 {sample_id}"
        rec.manual_reviewed = False
        rec.manual_aroma = ""
        rec.manual_taste = ""
        rec.manual_disposition = ""
        rec.manual_comment = ""
        self._save_round_snapshot()
        self._log(f"[{sample_id}] 已清除人工评审，恢复为「待评审」")
        self.records_updated.emit()
        return True, f"已恢复茶样 [{sample_id}] 为待评审"

    def _save_round_snapshot(self) -> None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = self.config_mgr.records_dir / f"round_{self.round_no}_{ts}.json"
        payload = {
            "round_no": self.round_no,
            "saved_at": ts,
            "records": {sid: rec.to_dict() for sid, rec in self.records.items()},
        }
        try:
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 启动/复位机械臂初始位（未设置时保持原位置不动）
    # ------------------------------------------------------------------
    def move_arms_to_home(self) -> None:
        if self._busy:
            self.error_occurred.emit("当前任务忙碌，请稍后再回初始位")
            return
        self._stop_event.clear()

        def _task():
            self._busy = True
            try:
                for slot in (OperationSlot.ARM1_HOME, OperationSlot.ARM2_HOME):
                    ok, msg = self.traj_mgr.execute_operation(
                        slot,
                        stop_event=self._stop_event,
                        progress_cb=self._log,
                    )
                    if not ok:
                        self.error_occurred.emit(msg)
            finally:
                self._busy = False

        self._worker_thread = threading.Thread(target=_task, daemon=True)
        self._worker_thread.start()

    # ------------------------------------------------------------------
    # UML 主流程人工交互节点
    # ------------------------------------------------------------------
    def start_sample_detection(self, sample_id: Optional[str] = None) -> None:
        if sample_id:
            self.select_sample(sample_id)
        else:
            self._set_stage(WorkflowStage.ASK_RAW_CAPTURE)

    def answer_capture_raw(self, yes: bool) -> None:
        if not yes:
            self._log("取消拍摄原茶，返回茶样选择")
            self._set_stage(WorkflowStage.IDLE)
            return
        self.capture_raw_tea()

    def capture_raw_tea(self) -> None:
        rec = self.current_record
        if rec is None:
            self.error_occurred.emit("请先选择茶样")
            return
        ts = time.strftime("%Y%m%d_%H%M%S")
        raw_path = self.config_mgr.captures_dir / f"r{self.round_no}_{rec.sample_id}_raw_{ts}.png"
        ok, msg, frame = self.cam_mgr.capture_image(CameraRole.RAW, raw_path)
        if not ok or frame is None:
            self.error_occurred.emit(msg)
            return

        ann_path = self.config_mgr.captures_dir / f"r{self.round_no}_{rec.sample_id}_raw_ann_{ts}.png"
        dry_feat = analyze_dry_tea(frame, annotated_save_path=ann_path)
        rec.raw_image_path = str(raw_path)
        rec.dry_features = dry_feat
        rec.timestamps["raw_captured"] = time.time()

        self._log(f"[{rec.sample_id}] 原茶拍摄完成：{dry_feat.summary}")
        if self.config_mgr.config.vision_ai.enable_raw_yolo_ar:
            try:
                ar_dets = self.yolo_detector.detect_sync(frame)
                ball_cnt = sum(1 for d in ar_dets if d.is_target)
                if ball_cnt > 0:
                    self._log(f"[{rec.sample_id}] ◈ AR物体识别({self.yolo_detector.engine_name})：锁定茶球 ×{ball_cnt}（共 {len(ar_dets)} 个目标）")
            except Exception:
                pass
        self.raw_image_updated.emit(str(raw_path), dry_feat.annotated_image_path)
        self._set_stage(WorkflowStage.CONFIRM_RAW_IMAGE)

    def answer_confirm_raw(self, confirmed: bool) -> None:
        if not confirmed:
            self._log("原茶图像未通过确认，重新拍摄")
            self.capture_raw_tea()
            return
        self._log(f"[{self.current_sample_id}] 原茶图像已确认，等待确认是否投茶")
        self._set_stage(WorkflowStage.ASK_FEED_TEA)

    def answer_feed_tea(self, yes: bool) -> None:
        if not yes:
            self._log("暂不投茶，继续等待指令")
            return
        if self._busy:
            self.error_occurred.emit("机械臂正在执行中，请勿重复触发")
            return

        rec = self.current_record
        if rec is None:
            return

        # 启动前先校验必要路径绑定，避免半途卡住
        required_slots = [
            OperationSlot.ARM1_FEED,
            OperationSlot.ARM1_HANDOVER,
            OperationSlot.ARM2_TO_HEATER,
            OperationSlot.ARM1_PRESS_WATER,
            OperationSlot.ARM2_TO_STEEP,
            OperationSlot.ARM2_TO_OBSERVE,
        ]
        missing = [
            s.display_name
            for s in required_slots
            if self.traj_mgr.resolve_binding(s, rec.sample_id) is None
        ]
        if missing:
            err = f"茶样 [{rec.sample_id}] 尚未绑定以下必需路径，请先在「路径示教与绑定」中配置：\n- " + "\n- ".join(missing)
            self._log(err)
            self.error_occurred.emit(err)
            return

        self._stop_event.clear()
        self._skip_wait_event.clear()
        self._worker_thread = threading.Thread(
            target=self._run_robot_brewing_sequence,
            args=(rec.sample_id,),
            daemon=True,
        )
        self._worker_thread.start()

    def reconfigure_vision_ai(self) -> Tuple[bool, str]:
        """应用最新的 YOLO/AR 原茶识别与取水断流检测配置。"""
        ok, msg = self.yolo_detector.configure(self.config_mgr.config.vision_ai)
        self.water_detector.cfg = self.config_mgr.config.vision_ai
        self._log(msg)
        return ok, msg

    def _resolve_water_camera_role(self) -> CameraRole:
        raw_val = (self.config_mgr.config.vision_ai.water_camera_role or "wrist_rm75").strip()
        try:
            return CameraRole(raw_val)
        except Exception:
            return CameraRole.WRIST_RM75

    def _run_countdown(
        self,
        label: str,
        total_seconds: int,
        monitor_water_cutoff: bool = False,
    ) -> Tuple[bool, float]:
        """阻塞等待指定秒数，期间发出倒计时信号；取水阶段旁路挂载 AI/AR 断流检测，原有倒计时与跳过完全兜底。"""
        self._skip_wait_event.clear()
        t_start = time.monotonic()
        total = max(0, int(total_seconds))

        vai = self.config_mgr.config.vision_ai
        use_water_ai = bool(monitor_water_cutoff and vai.enable_water_cutoff_detect)
        water_role = self._resolve_water_camera_role()
        last_seen_logged = False
        if use_water_ai:
            self.water_detector.start_session(vai)
            self._log(
                f"◈ 启动 AI/AR 取水断流监测（镜头：{water_role.display_name}，"
                f"保护期 {vai.water_min_guard_s:.0f}s，断流确认 {vai.water_stop_confirm_s:.1f}s，原倒计时继续兜底）"
            )

        try:
            while True:
                elapsed = time.monotonic() - t_start
                remain = max(0, int(round(total - elapsed)))
                self.countdown_updated.emit(label, remain, total)

                if use_water_ai:
                    w_frame = self.cam_mgr.get_frame(water_role)
                    if w_frame is not None:
                        yolo_has_water = None
                        w_cls = (vai.water_yolo_class or "").strip().lower()
                        if w_cls and (vai.yolo_model_path or "").strip():
                            try:
                                dets = self.yolo_detector.detect_sync(w_frame)
                                yolo_has_water = any(w_cls in d.label.lower() for d in dets)
                            except Exception:
                                yolo_has_water = None
                        snap = self.water_detector.update(w_frame, yolo_water_detected=yolo_has_water)
                        if snap.has_seen_flow and not last_seen_logged:
                            last_seen_logged = True
                            self._log(f"◈ [AR 水流监测] 已确认稳定出水（强度 {snap.flow_score:.0f}%），开始监测断流...")
                        if snap.triggered:
                            self._log(
                                f"✓ [AI/AR 断流确认] 连续 {snap.stop_target_s:.1f}s 无水流（已取水 {elapsed:.1f}s），"
                                "自动结束取水等待，准备执行机械臂2移杯至静泡区！"
                            )
                            self.countdown_updated.emit(label, 0, total)
                            return True, round(elapsed, 2)

                if remain <= 0:
                    return True, round(elapsed, 2)
                if self._stop_event.is_set():
                    return False, round(elapsed, 2)
                if self._skip_wait_event.is_set():
                    self._log(f"已手动跳过「{label}」（实际已等待 {elapsed:.1f}s）")
                    self.countdown_updated.emit(label, 0, total)
                    return True, round(elapsed, 2)
                time.sleep(0.12 if use_water_ai else 0.25)
        finally:
            if use_water_ai:
                self.water_detector.stop_session()

    def _run_robot_brewing_sequence(self, sample_id: str) -> None:
        self._busy = True
        rec = self.records[sample_id]
        try:
            # --- 阶段 0：仅在检测最开始执行前，双臂各回一次初始位（未设置则保持不动）---
            self._set_stage(WorkflowStage.ARM1_RUNNING)
            for home_slot in (OperationSlot.ARM1_HOME, OperationSlot.ARM2_HOME):
                ok, msg = self.traj_mgr.execute_operation(
                    home_slot, TrajectoryManager.GLOBAL_KEY, self._stop_event, self._log
                )
                if not ok:
                    raise RuntimeError(msg)

            # --- 阶段 1：机械臂 1 (RM65) 识码 -> 投茶 -> 放交界处（过程不自动回初始位）---

            # 1.1 识码路径（可选）+ 腕部相机自动扫码
            ok, msg = self.traj_mgr.execute_operation(
                OperationSlot.ARM1_SCAN, sample_id, self._stop_event, self._log
            )
            if not ok:
                raise RuntimeError(msg)

            wrist_frame = self.cam_mgr.get_frame(CameraRole.WRIST_RM65)
            if wrist_frame is not None:
                dets, _ = self.scanner.scan(wrist_frame, draw=False)
                if dets:
                    code = dets[0].data
                    rec.scanned_code = code
                    self.barcode_detected.emit(code)
                    if sample_id.upper() not in code.upper():
                        self._log(f"⚠ 识码提示：腕部相机识别到 [{code}]，与当前茶样 [{sample_id}] 不一致，请留意核对！")
                    else:
                        self._log(f"✓ 识码通过：识别到 [{code}]，与当前茶样 [{sample_id}] 匹配")
                else:
                    self._log(f"[{sample_id}] 腕部相机当前帧未检出二维码/条码，继续按绑定路径执行")

            # 1.2 投茶
            ok, msg = self.traj_mgr.execute_operation(
                OperationSlot.ARM1_FEED, sample_id, self._stop_event, self._log
            )
            if not ok:
                raise RuntimeError(msg)
            rec.timestamps["fed_tea"] = time.time()

            # 1.3 取杯放至交界处
            ok, msg = self.traj_mgr.execute_operation(
                OperationSlot.ARM1_HANDOVER, sample_id, self._stop_event, self._log
            )
            if not ok:
                raise RuntimeError(msg)

            # --- 阶段 2：机械臂 2 (RM75) 放到热水器 -> 机械臂 1 (RM65) 点击热水器取水 ---
            self._set_stage(WorkflowStage.ARM2_WATER_RUNNING)
            ok, msg = self.traj_mgr.execute_operation(
                OperationSlot.ARM2_TO_HEATER, sample_id, self._stop_event, self._log
            )
            if not ok:
                raise RuntimeError(msg)

            ok, msg = self.traj_mgr.execute_operation(
                OperationSlot.ARM1_PRESS_WATER, sample_id, self._stop_event, self._log
            )
            if not ok:
                raise RuntimeError(msg)
            rec.timestamps["water_start"] = time.time()

            # --- 阶段 3：等待取水结束（默认 2 分钟）---
            self._set_stage(WorkflowStage.WAIT_WATER)
            water_target = self.config_mgr.config.timer.water_wait_seconds
            rec.water_wait_target_s = water_target
            self._log(f"[{sample_id}] 开始等待取水结束（设定 {water_target} 秒）")
            ok_wait, actual_water = self._run_countdown("等待取水结束", water_target, monitor_water_cutoff=True)
            rec.water_wait_actual_s = actual_water
            rec.timestamps["water_end"] = time.time()
            if not ok_wait:
                raise RuntimeError("取水等待阶段被中止")

            # --- 阶段 4：机械臂 2 (RM75) 移杯至静泡区 ---
            self._set_stage(WorkflowStage.ARM2_STEEP_RUNNING)
            ok, msg = self.traj_mgr.execute_operation(
                OperationSlot.ARM2_TO_STEEP, sample_id, self._stop_event, self._log
            )
            if not ok:
                raise RuntimeError(msg)
            rec.timestamps["steep_start"] = time.time()

            # --- 阶段 5：静泡计时（默认 3 分钟）---
            self._set_stage(WorkflowStage.WAIT_STEEP)
            steep_target = self.config_mgr.config.timer.steep_wait_seconds
            rec.steep_target_s = steep_target
            self._log(f"[{sample_id}] 茶杯已到位，开始静泡计时（设定 {steep_target} 秒）")
            ok_steep, actual_steep = self._run_countdown("静泡计时中", steep_target)
            rec.steep_actual_s = actual_steep
            rec.timestamps["steep_end"] = time.time()
            if not ok_steep:
                raise RuntimeError("静泡计时阶段被中止")

            # 判断静泡是否超出容差（手动跳过调试时不误标超时，超出上限才标）
            tol = self.config_mgr.config.rules.steep_tolerance_s
            rec.steep_timeout_flag = (actual_steep - steep_target) > tol

            # --- 阶段 6：机械臂 2 (RM75) 移杯至观察区（过程不自动回初始位）---
            self._set_stage(WorkflowStage.ARM2_OBSERVE_RUNNING)
            ok, msg = self.traj_mgr.execute_operation(
                OperationSlot.ARM2_TO_OBSERVE, sample_id, self._stop_event, self._log
            )
            if not ok:
                raise RuntimeError(msg)
            rec.timestamps["at_observe"] = time.time()

            self._log(f"[{sample_id}] 茶杯已送至观察区，等待操作员确认是否拍摄泡好的茶")
            self._set_stage(WorkflowStage.ASK_BREW_CAPTURE)

        except Exception as exc:
            self._log(f"❌ 流程中断：{exc}")
            self.error_occurred.emit(str(exc))
            self._set_stage(WorkflowStage.IDLE)
        finally:
            self._busy = False

    def skip_current_wait(self) -> None:
        if self.stage in (WorkflowStage.WAIT_WATER, WorkflowStage.WAIT_STEEP):
            self._skip_wait_event.set()

    def answer_capture_brew(self, yes: bool) -> None:
        if not yes:
            self._log("暂不拍摄成品茶，继续等待指令")
            return
        self.capture_brew_tea()

    def capture_brew_tea(self) -> None:
        rec = self.current_record
        if rec is None:
            return
        ts = time.strftime("%Y%m%d_%H%M%S")
        brew1_path = self.config_mgr.captures_dir / f"r{self.round_no}_{rec.sample_id}_brew1_{ts}.png"
        brew2_path = self.config_mgr.captures_dir / f"r{self.round_no}_{rec.sample_id}_brew2_{ts}.png"

        ok1, msg1, frame1 = self.cam_mgr.capture_image(CameraRole.BREW1, brew1_path)
        ok2, msg2, frame2 = self.cam_mgr.capture_image(CameraRole.BREW2, brew2_path)
        if not ok1 and not ok2:
            self.error_occurred.emit(f"两路成品摄像头均无可用画面：{msg1} / {msg2}")
            return

        primary_frame = frame1 if ok1 and frame1 is not None else frame2
        primary_path = str(brew1_path) if ok1 else str(brew2_path)
        rec.brew_image_path = primary_path
        rec.brew2_image_path = str(brew2_path) if ok2 else ""

        ref_rec = self.get_reference_record()
        ref_soup = None if (rec.is_reference or ref_rec is None) else ref_rec.soup_features
        ann_path = self.config_mgr.captures_dir / f"r{self.round_no}_{rec.sample_id}_brew_ann_{ts}.png"
        soup_feat = analyze_tea_soup(primary_frame, annotated_save_path=ann_path, reference_soup=ref_soup)

        rec.soup_features = soup_feat
        rec.timestamps["brew_captured"] = time.time()

        de_txt = f"ΔE*ab={soup_feat.delta_e:.2f}" if soup_feat.delta_e is not None else "基准"
        cam_note = "双成品镜头已同步归档" if (ok1 and ok2) else ("成品1已归档" if ok1 else "成品2已归档")
        self._log(
            f"[{rec.sample_id}] 成品茶拍摄完成（{cam_note}）："
            f"Lab({soup_feat.lab_l:.1f}, {soup_feat.lab_a:.1f}, {soup_feat.lab_b:.1f}) | {de_txt}"
        )
        self.brew_image_updated.emit(primary_path, soup_feat.annotated_image_path)
        self._set_stage(WorkflowStage.CONFIRM_BREW_IMAGE)

    def answer_retake_brew(self, retake: bool) -> None:
        if retake:
            self._log("选择重拍成品茶")
            self.capture_brew_tea()
            return
        self.run_ai_review()

    def run_ai_review(self) -> None:
        rec = self.current_record
        if rec is None:
            return
        self._set_stage(WorkflowStage.AI_ANALYZING)
        self._log(f"[{rec.sample_id}] 正在调用 AI (DeepSeek) 进行综合审评...")

        def _ai_task():
            self._busy = True
            try:
                self.reviewer.update_config(self.config_mgr.config.ai, self.config_mgr.config.rules)
                ref_rec = self.get_reference_record()
                res = self.reviewer.review(rec, ref_record=ref_rec)
                rec.ai_review = res
                rec.timestamps["ai_reviewed"] = time.time()
                self._save_round_snapshot()
                self._log(f"[{rec.sample_id}] AI 审评完成（{res.source}）：{res.disposition}")
                self._set_stage(WorkflowStage.COMPLETED)
            except Exception as exc:
                self._log(f"AI 审评异常：{exc}")
                self.error_occurred.emit(f"AI 审评异常：{exc}")
                self._set_stage(WorkflowStage.CONFIRM_BREW_IMAGE)
            finally:
                self._busy = False

        threading.Thread(target=_ai_task, daemon=True).start()

    # ------------------------------------------------------------------
    # 急停 & 一键生成 Mock 演示路径（便于无实机测试）
    # ------------------------------------------------------------------
    def emergency_stop(self) -> None:
        self._stop_event.set()
        self._skip_wait_event.set()
        self.water_detector.stop_session()
        self.arm_mgr.emergency_stop_all()
        self._log("🛑 已触发全局急停！双臂已停止运动。")
        self._set_stage(WorkflowStage.IDLE)

    def create_demo_mock_trajectories_and_bind(self) -> str:
        """一键创建一套模拟演示轨迹并绑定到通用槽位，方便无实机时直接跑通完整 UML 流程。"""
        demos = [
            (
                OperationSlot.ARM1_HOME,
                "演示_臂1初始位",
                ArmId.ARM1_RM65,
                [TrajectoryStep(StepType.JOINT_MOVE.value, joints=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], note="臂1初始位")],
            ),
            (
                OperationSlot.ARM2_HOME,
                "演示_臂2初始位",
                ArmId.ARM2_RM75,
                [TrajectoryStep(StepType.JOINT_MOVE.value, joints=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], note="臂2初始位")],
            ),
            (
                OperationSlot.ARM1_SCAN,
                "演示_臂1识码",
                ArmId.ARM1_RM65,
                [TrajectoryStep(StepType.JOINT_MOVE.value, joints=[10.0, -15.0, 30.0, 0.0, 45.0, 0.0], note="移至码位")],
            ),
            (
                OperationSlot.ARM1_FEED,
                "演示_臂1投茶",
                ArmId.ARM1_RM65,
                [
                    TrajectoryStep(StepType.JOINT_MOVE.value, joints=[15.0, -20.0, 40.0, 0.0, 50.0, 0.0], note="靠近料杯"),
                    TrajectoryStep(StepType.GRIPPER_PICK.value, speed=500, force=300, note="夹取料杯"),
                    TrajectoryStep(StepType.JOINT_MOVE.value, joints=[35.0, -10.0, 35.0, 0.0, 75.0, 90.0], note="倾倒投茶"),
                    TrajectoryStep(StepType.GRIPPER_RELEASE.value, speed=500, note="放回料杯"),
                ],
            ),
            (
                OperationSlot.ARM1_HANDOVER,
                "演示_臂1放交界处",
                ArmId.ARM1_RM65,
                [
                    TrajectoryStep(StepType.GRIPPER_PICK.value, speed=500, force=300, note="夹取茶杯"),
                    TrajectoryStep(StepType.JOINT_MOVE.value, joints=[60.0, -15.0, 30.0, 0.0, 40.0, 0.0], note="移至交界处"),
                    TrajectoryStep(StepType.GRIPPER_RELEASE.value, speed=500, note="松开茶杯"),
                ],
            ),
            (
                OperationSlot.ARM2_TO_HEATER,
                "演示_臂2放热水器",
                ArmId.ARM2_RM75,
                [
                    TrajectoryStep(StepType.JOINT_MOVE.value, joints=[-30.0, 20.0, 0.0, 40.0, 0.0, 30.0, 0.0], note="交界取杯"),
                    TrajectoryStep(StepType.GRIPPER_PICK.value, speed=500, force=300, note="夹稳茶杯"),
                    TrajectoryStep(StepType.JOINT_MOVE.value, joints=[-10.0, 25.0, 0.0, 45.0, 0.0, 35.0, 0.0], note="送入热水器"),
                    TrajectoryStep(StepType.GRIPPER_RELEASE.value, speed=500, note="放稳松爪"),
                ],
            ),
            (
                OperationSlot.ARM1_PRESS_WATER,
                "演示_臂1点击取水",
                ArmId.ARM1_RM65,
                [
                    TrajectoryStep(StepType.JOINT_MOVE.value, joints=[-5.0, 15.0, 50.0, 0.0, 40.0, 0.0], note="按压取水键"),
                    TrajectoryStep(StepType.WAIT.value, duration=0.3, note="按键保持"),
                    TrajectoryStep(StepType.JOINT_MOVE.value, joints=[-5.0, 10.0, 40.0, 0.0, 30.0, 0.0], note="退位"),
                ],
            ),
            (
                OperationSlot.ARM2_TO_STEEP,
                "演示_臂2放静泡区",
                ArmId.ARM2_RM75,
                [
                    TrajectoryStep(StepType.GRIPPER_PICK.value, speed=500, force=300, note="夹取热水杯"),
                    TrajectoryStep(StepType.JOINT_MOVE.value, joints=[15.0, 25.0, 0.0, 45.0, 0.0, 35.0, 0.0], note="移至静泡区"),
                    TrajectoryStep(StepType.GRIPPER_RELEASE.value, speed=500, note="放稳松爪"),
                ],
            ),
            (
                OperationSlot.ARM2_TO_OBSERVE,
                "演示_臂2放观察区",
                ArmId.ARM2_RM75,
                [
                    TrajectoryStep(StepType.GRIPPER_PICK.value, speed=500, force=300, note="静泡区取杯"),
                    TrajectoryStep(StepType.JOINT_MOVE.value, joints=[45.0, 20.0, 0.0, 40.0, 0.0, 30.0, 0.0], note="送至观察区"),
                    TrajectoryStep(StepType.GRIPPER_RELEASE.value, speed=500, note="放稳退位"),
                ],
            ),
        ]

        for slot, name, arm_id, steps in demos:
            traj = Trajectory(
                name=name,
                arm_id=arm_id.value,
                dof=arm_id.dof,
                mode=TrajectoryMode.WAYPOINT.value,
                steps=steps,
                description="自动生成的模拟演示轨迹",
            )
            self.traj_mgr.save_trajectory(traj)
            self.traj_mgr.bind_operation(slot, name, sample_id=TrajectoryManager.GLOBAL_KEY)

        msg = "已一键生成 9 条模拟演示轨迹并完成全局默认绑定！"
        self._log(msg)
        return msg
