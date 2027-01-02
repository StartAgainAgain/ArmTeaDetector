"""核心模块与端到端 Mock 流程自动化测试。"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtWidgets import QApplication

from tea_review_robot.ai.deepseek_reviewer import DeepSeekReviewer
from tea_review_robot.config.models import (
    ArmId,
    CameraRole,
    OperationSlot,
    StepType,
    Trajectory,
    TrajectoryMode,
    TrajectoryStep,
)
from tea_review_robot.config.settings import ConfigManager
from tea_review_robot.robot.arm_driver import DualArmManager
from tea_review_robot.robot.trajectory_manager import TrajectoryManager
from tea_review_robot.ui.control_window import ControlWindow
from tea_review_robot.ui.display_window import DisplayWindow
from tea_review_robot.vision.barcode_scanner import BarcodeScanner
from tea_review_robot.vision.camera_manager import CameraManager
from tea_review_robot.vision.tea_analyzer import analyze_dry_tea, analyze_tea_soup
from tea_review_robot.workflow.controller import WorkflowController, WorkflowStage


_APP = QApplication.instance() or QApplication([])


class TestTeaReviewRobot(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.cfg_mgr = ConfigManager(data_dir=self.tmp_dir.name)
        self.cfg_mgr.config.arm.mock_mode = True
        self.cfg_mgr.config.camera.mock_mode = True
        self.cfg_mgr.config.timer.water_wait_seconds = 1
        self.cfg_mgr.config.timer.steep_wait_seconds = 1
        self.cfg_mgr.save()

        self.arm_mgr = DualArmManager(self.cfg_mgr.config.arm)
        self.arm_mgr.connect_all()
        self.traj_mgr = TrajectoryManager(
            self.arm_mgr, self.cfg_mgr.trajectories_path, self.cfg_mgr.bindings_path
        )
        self.cam_mgr = CameraManager(self.cfg_mgr.config.camera)
        self.cam_mgr.start_all()
        self.scanner = BarcodeScanner()
        self.reviewer = DeepSeekReviewer(self.cfg_mgr.config.ai, self.cfg_mgr.config.rules)
        self.controller = WorkflowController(
            self.cfg_mgr, self.arm_mgr, self.traj_mgr, self.cam_mgr, self.scanner, self.reviewer
        )
        # 等待 Mock 摄像头出第一帧
        for _ in range(20):
            if self.cam_mgr.get_frame(CameraRole.RAW) is not None and self.cam_mgr.get_frame(CameraRole.BREW1) is not None:
                break
            time.sleep(0.05)

    def tearDown(self):
        self.cam_mgr.stop_all()
        self.arm_mgr.disconnect_all()
        self.tmp_dir.cleanup()

    def test_01_arm_dof_and_home_safety(self):
        """验证 RM65 (6轴) / RM75 (7轴) 自由度校验，及未设置初始位时保持原位置不动。"""
        ok1, j1 = self.arm_mgr.get_arm(ArmId.ARM1_RM65).get_joint_degrees()
        ok2, j2 = self.arm_mgr.get_arm(ArmId.ARM2_RM75).get_joint_degrees()
        self.assertTrue(ok1 and len(j1) == 6)
        self.assertTrue(ok2 and len(j2) == 7)

        # 未设置初始位 -> 应返回 True 且提示保持原位置不动
        ok_home, msg = self.traj_mgr.execute_operation(OperationSlot.ARM1_HOME)
        self.assertTrue(ok_home)
        self.assertIn("保持原位置不动", msg)

    def test_02_dual_mode_recording_and_binding_guard(self):
        """验证连续轨迹录制（含夹爪动作插入）、关键路点录制及跨臂绑定防护。"""
        # 连续录制 1 号臂 RM65
        ok, _ = self.traj_mgr.start_continuous_recording(ArmId.ARM1_RM65, sample_rate_hz=20.0)
        self.assertTrue(ok)
        time.sleep(0.2)
        ok_ins, _ = self.traj_mgr.insert_recording_step(
            TrajectoryStep(StepType.GRIPPER_PICK.value, speed=500, force=300)
        )
        self.assertTrue(ok_ins)
        time.sleep(0.15)
        ok_stop, _, traj = self.traj_mgr.stop_continuous_recording("测试_臂1连续投茶")
        self.assertTrue(ok_stop)
        self.assertIsNotNone(traj)
        self.assertEqual(traj.mode, TrajectoryMode.CONTINUOUS.value)
        self.assertEqual(traj.dof, 6)

        # 绑定到 1 号臂槽位成功
        ok_b1, _ = self.traj_mgr.bind_operation(OperationSlot.ARM1_FEED, "测试_臂1连续投茶", sample_id="A")
        self.assertTrue(ok_b1)
        # 绑定到 2 号臂槽位必须被拦截
        ok_b2, _ = self.traj_mgr.bind_operation(OperationSlot.ARM2_TO_HEATER, "测试_臂1连续投茶", sample_id="A")
        self.assertFalse(ok_b2)
        # 解绑成功
        ok_u, _ = self.traj_mgr.unbind_operation(OperationSlot.ARM1_FEED, sample_id="A")
        self.assertTrue(ok_u)
        self.assertIsNone(self.traj_mgr.get_direct_binding(OperationSlot.ARM1_FEED, "A"))

    def test_03_vision_dry_and_soup_analysis(self):
        """验证干茶碎片/圆整度分析与茶汤 Lab / ΔE*ab 对比分析。"""
        self.cam_mgr.set_sample_hint("R")
        time.sleep(0.15)
        raw_r = self.cam_mgr.get_frame(CameraRole.RAW)
        brew_r = self.cam_mgr.get_frame(CameraRole.BREW1)
        dry_r = analyze_dry_tea(raw_r)
        soup_r = analyze_tea_soup(brew_r)
        self.assertTrue(dry_r.quality_valid and dry_r.particle_count > 10)
        self.assertTrue(soup_r.quality_valid and soup_r.delta_e is None)

        self.cam_mgr.set_sample_hint("B")
        time.sleep(0.15)
        brew_b = self.cam_mgr.get_frame(CameraRole.BREW1)
        soup_b = analyze_tea_soup(brew_b, reference_soup=soup_r)
        self.assertTrue(soup_b.quality_valid)
        self.assertIsNotNone(soup_b.delta_e)
        self.assertGreater(soup_b.delta_e, 0.5)

    def test_04_end_to_end_uml_workflow_and_ui(self):
        """端到端跑通完整 UML 流程并验证 QtPy 控制 UI 与显示 UI 协同渲染。"""
        self.controller.create_demo_mock_trajectories_and_bind()

        display_win = DisplayWindow(self.controller, self.cam_mgr)
        control_win = ControlWindow(
            self.cfg_mgr,
            self.arm_mgr,
            self.traj_mgr,
            self.cam_mgr,
            self.scanner,
            self.controller,
            display_win,
        )
        display_win.show()
        control_win.show()
        _APP.processEvents()

        # 执行 R 参照样完整流程
        self.controller.select_sample("R")
        self.assertEqual(self.controller.stage, WorkflowStage.ASK_RAW_CAPTURE)
        self.controller.answer_capture_raw(True)
        self.assertEqual(self.controller.stage, WorkflowStage.CONFIRM_RAW_IMAGE)
        self.controller.answer_confirm_raw(True)
        self.assertEqual(self.controller.stage, WorkflowStage.ASK_FEED_TEA)
        self.controller.answer_feed_tea(True)

        # 等待后台双臂 + 取水(1s) + 静泡(1s) 完成进入 ASK_BREW_CAPTURE
        deadline = time.time() + 15.0
        while time.time() < deadline and self.controller.stage != WorkflowStage.ASK_BREW_CAPTURE:
            _APP.processEvents()
            time.sleep(0.05)
        self.assertEqual(self.controller.stage, WorkflowStage.ASK_BREW_CAPTURE)

        # 拍摄成品并确认调用 AI (本地降级)
        self.controller.answer_capture_brew(True)
        self.assertEqual(self.controller.stage, WorkflowStage.CONFIRM_BREW_IMAGE)
        self.controller.answer_retake_brew(False)

        deadline = time.time() + 8.0
        while time.time() < deadline and self.controller.stage != WorkflowStage.COMPLETED:
            _APP.processEvents()
            time.sleep(0.05)
        self.assertEqual(self.controller.stage, WorkflowStage.COMPLETED)

        rec_r = self.controller.records["R"]
        self.assertIsNotNone(rec_r.dry_features)
        self.assertIsNotNone(rec_r.soup_features)
        self.assertIsNotNone(rec_r.ai_review)
        self.assertEqual(rec_r.ai_review.disposition, "参照基准")

        _APP.processEvents()
        control_win.close()
        display_win.close()

    def test_05_yolo_ar_and_water_cutoff_state_machine(self):
        """验证原茶通用 AR 茶球识别及 RM75 D405 取水断流三态防抖状态机。"""
        import cv2
        import numpy as np
        from tea_review_robot.config.settings import VisionAIConfig
        from tea_review_robot.vision.water_flow_detector import WaterFlowDetector, WaterFlowState
        from tea_review_robot.vision.yolo_detector import TeaYoloARDetector

        # 1. 原茶通用 AR 物体识别：在 Mock 干茶帧上应检出茶球
        raw_frame = self.cam_mgr.get_frame(CameraRole.RAW)
        det = TeaYoloARDetector(VisionAIConfig(enable_raw_yolo_ar=True, yolo_model_path=""))
        objs = det.detect_sync(raw_frame)
        self.assertTrue(any(o.is_target and o.label == "茶球" for o in objs))

        # 2. 取水断流状态机：保护期 + 稳定水流 -> 短暂抖动不误触 -> 连续无水流 3s 触发断流
        wcfg = VisionAIConfig(
            water_min_guard_s=2.0,
            water_flow_threshold=12.0,
            water_stop_confirm_s=3.0,
        )
        wd = WaterFlowDetector(wcfg)
        wd.start_session(wcfg, now_t=0.0)

        rng = np.random.default_rng(7)
        base_bg = np.full((480, 640, 3), (38, 42, 46), dtype=np.uint8)

        def _make_pouring_frame(step_i: int) -> np.ndarray:
            f = base_bg.copy()
            # 在中央 ROI 绘制模拟高频闪烁向下流动的白亮水柱
            for y in range(90, 380, 12):
                y_off = (y + step_i * 7) % 300 + 85
                x_jit = int(rng.integers(-4, 5))
                cv2.line(f, (315 + x_jit, y_off), (325 + x_jit, min(400, y_off + 18)), (225, 240, 250), 6)
            return f

        # t = 0.0 -> 3.0s 持续注水，应进入 FLOWING 且不触发断流
        t = 0.0
        for i in range(1, 16):
            t = i * 0.2
            snap = wd.update(_make_pouring_frame(i), now_t=t)
            self.assertFalse(snap.triggered)
        self.assertEqual(wd.get_snapshot().state, WaterFlowState.FLOWING)

        # t = 3.2 -> 3.8s 短暂静止 0.6s 再恢复水流，不应误触发且应清零断流计时
        for i in range(3):
            t += 0.2
            snap = wd.update(base_bg, now_t=t)
            self.assertFalse(snap.triggered)
        for i in range(5):
            t += 0.2
            snap = wd.update(_make_pouring_frame(50 + i), now_t=t)
            self.assertFalse(snap.triggered)
        self.assertEqual(wd.get_snapshot().stop_elapsed_s, 0.0)

        # 彻底断流：连续静止 4.0s（超过 3.0s 确认阈值），必须触发断流
        triggered = False
        for _ in range(25):
            t += 0.2
            snap = wd.update(base_bg, now_t=t)
            if snap.triggered:
                triggered = True
                break
        self.assertTrue(triggered)
        self.assertEqual(wd.get_snapshot().state, WaterFlowState.STOPPED)


if __name__ == "__main__":
    unittest.main(verbosity=2)
