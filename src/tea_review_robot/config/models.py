"""核心数据模型定义：机械臂轨迹、操作绑定、茶样记录、视觉特征与 AI 审评结果。"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Any
import time


class ArmId(str, Enum):
    ARM1_RM65 = "arm1"
    ARM2_RM75 = "arm2"

    @property
    def display_name(self) -> str:
        return "机械臂1 (RM65-6轴)" if self == ArmId.ARM1_RM65 else "机械臂2 (RM75-7轴)"

    @property
    def dof(self) -> int:
        return 6 if self == ArmId.ARM1_RM65 else 7


class EndEffectorType(str, Enum):
    NONE = "none"
    ZHIXING_GRIPPER = "zhixing_gripper"   # 知行二指电爪 (Modbus RTU)
    OYMOTION_ROHAND = "oymotion_rohand"   # 傲意 RH-A001 六自由度灵巧手 (Modbus RTU)

    @property
    def display_name(self) -> str:
        mapping = {
            EndEffectorType.NONE: "无末端",
            EndEffectorType.ZHIXING_GRIPPER: "知行夹爪",
            EndEffectorType.OYMOTION_ROHAND: "傲意灵巧手 (RH-A001)",
        }
        return mapping[self]


class CameraRole(str, Enum):
    RAW = "raw"                # 原料摄像头 (USB · 拍原茶)
    BREW1 = "brew1"            # 成品摄像头 1 (USB · 拍泡好茶主视角)
    BREW2 = "brew2"            # 成品摄像头 2 (USB · 拍泡好茶副视角)
    WRIST_RM65 = "wrist_rm65"  # RM65 腕部识码相机 (D405)
    WRIST_RM75 = "wrist_rm75"  # RM75 腕部监控相机 (D405)
    OVERVIEW = "overview"      # 全局场景摄像头 (USB)

    @property
    def display_name(self) -> str:
        mapping = {
            CameraRole.RAW: "原料摄像头 (USB)",
            CameraRole.BREW1: "成品摄像头 1 (USB)",
            CameraRole.BREW2: "成品摄像头 2 (USB)",
            CameraRole.WRIST_RM65: "RM65 腕部 (D405·识码)",
            CameraRole.WRIST_RM75: "RM75 腕部 (D405)",
            CameraRole.OVERVIEW: "全局场景 (USB)",
        }
        return mapping[self]

    @property
    def is_d405(self) -> bool:
        return self in (CameraRole.WRIST_RM65, CameraRole.WRIST_RM75)


class TrajectoryMode(str, Enum):
    CONTINUOUS = "continuous"  # 连续采样录制
    WAYPOINT = "waypoint"      # 关键路点逐点录制


class StepType(str, Enum):
    JOINT_MOVE = "joint_move"        # 关节运动 (movej)
    JOINT_CANFD = "joint_canfd"      # 连续轨迹透传点 (movej_canfd)
    GRIPPER_PICK = "gripper_pick"    # 知行夹爪夹紧
    GRIPPER_RELEASE = "gripper_release"  # 知行夹爪松开
    GRIPPER_POS = "gripper_pos"      # 知行夹爪指定开合度 (0~1000)
    HAND_POSE = "hand_pose"          # 傲意灵巧手 6 自由度姿态 (0~1000)
    WAIT = "wait"                    # 短暂停顿 (秒)


class OperationSlot(str, Enum):
    """UML 流程图定义的标准化业务操作槽位。"""
    ARM1_HOME = "arm1_home"
    ARM2_HOME = "arm2_home"
    ARM1_SCAN = "arm1_scan"            # 1号臂识码路径 (可选)
    ARM1_FEED = "arm1_feed"            # 1号臂投茶路径 (含手部动作)
    ARM1_HANDOVER = "arm1_handover"    # 1号臂取茶杯放置到交界处 (含手部动作)
    ARM2_TO_HEATER = "arm2_to_heater"  # 2号臂放置茶杯到热水器 (含手部动作)
    ARM2_PRESS_WATER = "arm2_press_water"  # 2号臂点击热水器取水
    ARM2_TO_STEEP = "arm2_to_steep"    # 2号臂取茶杯放置到静泡区 (含手部动作)
    ARM2_TO_OBSERVE = "arm2_to_observe"  # 2号臂取茶杯从静泡区放置到观察区 (含手部动作)

    @property
    def display_name(self) -> str:
        names = {
            OperationSlot.ARM1_HOME: "机械臂1 (RM65) 初始位置",
            OperationSlot.ARM2_HOME: "机械臂2 (RM75) 初始位置",
            OperationSlot.ARM1_SCAN: "机械臂1 识码路径 (可选)",
            OperationSlot.ARM1_FEED: "机械臂1 投茶路径 (含夹爪)",
            OperationSlot.ARM1_HANDOVER: "机械臂1 取杯放至交界处 (含夹爪)",
            OperationSlot.ARM2_TO_HEATER: "机械臂2 放杯至热水器 (含夹爪)",
            OperationSlot.ARM2_PRESS_WATER: "机械臂2 点击热水器取水",
            OperationSlot.ARM2_TO_STEEP: "机械臂2 放杯至静泡区 (含夹爪)",
            OperationSlot.ARM2_TO_OBSERVE: "机械臂2 放杯至观察区 (含夹爪)",
        }
        return names[self]

    @property
    def arm_id(self) -> ArmId:
        if self.value.startswith("arm1_"):
            return ArmId.ARM1_RM65
        return ArmId.ARM2_RM75

    @property
    def is_per_sample(self) -> bool:
        """是否支持按茶样 x 单独绑定（初始位置为全局通用）。"""
        return self not in (OperationSlot.ARM1_HOME, OperationSlot.ARM2_HOME)


@dataclass
class TrajectoryStep:
    step_type: str  # StepType.value
    joints: List[float] = field(default_factory=list)
    speed: int = 25          # 机械臂速度百分比 (1-100) 或夹爪速度 (1-100)
    force: int = 40          # 夹爪力度 (1-100)
    position: int = 500      # 独立夹爪步骤的目标位置 (0-1000)
    duration: float = 0.0    # 等待秒数或采样间隔
    note: str = ""
    # 一体化路点字段：在 JOINT_MOVE 路点到位后同步执行并等待末端到位
    gripper_pos: Optional[int] = None
    gripper_speed: int = 50
    gripper_force: int = 40
    # 傲意灵巧手 6 自由度目标位置 [拇指弯, 食指, 中指, 无名指, 小指, 拇指旋] (0~1000)
    hand_pos: Optional[List[int]] = None
    hand_posture: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrajectoryStep":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class Trajectory:
    name: str
    arm_id: str  # ArmId.value ("arm1" or "arm2")
    dof: int     # 6 for RM65, 7 for RM75
    mode: str = TrajectoryMode.WAYPOINT.value
    sample_rate_hz: float = 20.0
    steps: List[TrajectoryStep] = field(default_factory=list)
    description: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["steps"] = [s.to_dict() for s in self.steps]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Trajectory":
        steps = [TrajectoryStep.from_dict(s) for s in data.get("steps", [])]
        kwargs = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and k != "steps"}
        return cls(steps=steps, **kwargs)


@dataclass
class DryTeaFeatures:
    """干茶视觉分析指标。"""
    fragment_ratio_pct: float = 0.0     # 疑似碎片面积占比 (%)
    particle_count: int = 0             # 识别颗粒数
    avg_roundness: float = 0.0          # 平均圆整度 (0~1)
    mean_lab: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    shape_desc: str = ""                # 形状简评 (如 紧结圆整 / 尚匀)
    color_desc: str = ""                # 干茶色泽简评 (如 墨绿 / 灰绿)
    cleanliness_pct: float = 100.0      # 净度估算 (%)
    cleanliness_desc: str = ""          # 净度简评 (如 洁净 / 含杂)
    quality_valid: bool = True
    annotated_image_path: str = ""
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DryTeaFeatures":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class TeaSoupFeatures:
    """茶汤颜色与叶底辅助分析指标。"""
    lab_l: float = 0.0
    lab_a: float = 0.0
    lab_b: float = 0.0
    delta_e: Optional[float] = None     # 与同轮参照样 R 的相对色差 ΔE*ab
    color_shift_desc: str = ""          # 明暗/偏色方向描述
    valid_roi_ratio: float = 1.0        # 有效汤面占比
    leaf_ratio_pct: float = 0.0         # 杯内可见叶底面积占比 (%)
    leaf_base_desc: str = ""            # 叶底视觉辅助简评
    quality_valid: bool = True
    annotated_image_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TeaSoupFeatures":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class AIReviewResult:
    """AI (DeepSeek) 审评输出。"""
    source: str = "deepseek"            # "deepseek" 或 "local_fallback"
    disposition: str = "待评"           # 参照 / 转人工审评 / 复查整碎 / 复查汤色 / 计时超限建议复做
    summary: str = ""                   # 简短结论
    detailed_report: str = ""           # 详细标准术语评语
    flags: List[str] = field(default_factory=list)
    item_notes: Dict[str, str] = field(default_factory=dict)  # 各勾选审评项的简明对照文本
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AIReviewResult":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class TeaSampleRecord:
    """单个茶样在当前轮次的完整制样与审评记录。"""
    sample_id: str                      # 如 "R", "A", "B"
    label: str                          # 如 "成交样 (R)", "生产样 A", "生产样 B"
    is_reference: bool = False
    round_no: int = 1
    status: str = "待检测"
    scanned_code: str = ""              # 腕部相机识别到的二维码/条码
    raw_image_path: str = ""            # 干茶原图路径
    brew_image_path: str = ""           # 泡好茶原图路径 (成品摄像头1)
    brew2_image_path: str = ""          # 泡好茶副视角原图路径 (成品摄像头2)
    water_wait_target_s: int = 120      # 设定取水等待时长 (秒)
    water_wait_actual_s: float = 0.0    # 实际取水耗时 (秒)
    steep_target_s: int = 180           # 设定静泡时长 (秒)
    steep_actual_s: float = 0.0         # 实际静泡时长 (秒)
    steep_timeout_flag: bool = False    # 是否静泡超时
    timestamps: Dict[str, float] = field(default_factory=dict)
    dry_features: Optional[DryTeaFeatures] = None
    soup_features: Optional[TeaSoupFeatures] = None
    ai_review: Optional[AIReviewResult] = None
    # 人工感官复核意见（独立可选：点击「待评审/已评审」弹窗填写或查看）
    manual_reviewed: bool = False
    manual_aroma: str = ""
    manual_taste: str = ""
    manual_disposition: str = ""
    manual_comment: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.dry_features:
            d["dry_features"] = self.dry_features.to_dict()
        if self.soup_features:
            d["soup_features"] = self.soup_features.to_dict()
        if self.ai_review:
            d["ai_review"] = self.ai_review.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TeaSampleRecord":
        kwargs = {
            k: v for k, v in data.items()
            if k in cls.__dataclass_fields__ and k not in ("dry_features", "soup_features", "ai_review")
        }
        rec = cls(**kwargs)
        if data.get("dry_features"):
            rec.dry_features = DryTeaFeatures.from_dict(data["dry_features"])
        if data.get("soup_features"):
            rec.soup_features = TeaSoupFeatures.from_dict(data["soup_features"])
        if data.get("ai_review"):
            rec.ai_review = AIReviewResult.from_dict(data["ai_review"])
        return rec
