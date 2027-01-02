"""系统配置持久化管理（双臂、三路 D405 相机、审评规则、计时、AI API、茶样列表）。"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Any
import json


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class ArmConfig:
    arm1_ip: str = "192.168.1.18"
    arm1_port: int = 8080
    arm1_model: str = "RM65"
    arm1_dof: int = 6
    arm1_end_effector: str = "oymotion_rohand"   # RM65 末端：傲意灵巧手 RH-A001
    arm1_rohand_slave_id: int = 2                # 傲意灵巧手默认 Modbus 从站 ID
    arm2_ip: str = "192.168.1.19"
    arm2_port: int = 8080
    arm2_model: str = "RM75"
    arm2_dof: int = 7
    arm2_end_effector: str = "zhixing_gripper"   # RM75 末端：知行夹爪
    default_speed: int = 25          # 默认关节运动速度百分比 (1-100)
    gripper_speed: int = 500         # 知行夹爪默认速度 (1-1000)
    gripper_force: int = 300         # 知行夹爪默认力度 (1-1000)
    hand_presets: Dict[str, List[int]] = field(
        default_factory=lambda: {
            "全张开": [0, 0, 0, 0, 0, 0],
            "捏取料杯": [550, 620, 580, 200, 150, 750],
            "握持茶杯": [520, 680, 700, 680, 650, 820],
            "轻放松手": [150, 150, 150, 150, 150, 500],
        }
    )
    mock_mode: bool = True           # 无实机时默认可开启模拟模式，连接实机时关闭


@dataclass
class CameraConfig:
    # 4 路 USB 摄像头设备路径或索引 (如 "/dev/video0" 或 "0")
    raw_usb: str = ""                # 原料摄像头 (USB)
    brew1_usb: str = ""              # 成品摄像头 1 (USB)
    brew2_usb: str = ""              # 成品摄像头 2 (USB)
    overview_usb: str = ""           # 全局场景摄像头 (USB)
    # 2 路 RealSense D405 摄像头序列号
    wrist_rm65_serial: str = ""      # RM65 臂腕部 D405 序列号
    wrist_rm75_serial: str = ""      # RM75 臂腕部 D405 序列号
    width: int = 640
    height: int = 480
    fps: int = 15
    lock_exposure: bool = False      # 是否手动锁定曝光
    exposure_value: int = 10000      # 微秒 (D405 手动曝光参考值)
    lock_white_balance: bool = False # 是否手动锁定白平衡
    white_balance_value: int = 4600  # 色温 K
    mock_mode: bool = True           # 无实机相机时自动回退模拟画面


@dataclass
class RulesConfig:
    """精制珠茶检测规则（GB/T 23776-2018 & GB/T 14487-2017）。"""
    focus_items: List[str] = field(
        default_factory=lambda: ["形状", "色泽", "整碎", "净度", "汤色", "香气", "滋味", "叶底"]
    )
    fragment_diff_threshold_pct: float = 2.0  # 碎片面积占比与参照样差值告警阈值 (百分点)
    delta_e_threshold: float = 3.0            # 汤色相对色差 ΔE*ab 告警阈值
    steep_tolerance_s: int = 5                # 静泡计时容差 (±秒)
    custom_rule_note: str = (
        "依据 GB/T 23776-2018《茶叶感官审评方法》与 GB/T 14487-2017《茶叶感官审评术语》，"
        "精制珠茶重点关注形状、色泽、整碎、净度、汤色、香气、滋味、叶底八项。"
        "系统基于原茶与原杯茶汤图像提供外形碎片提示与相对汤色数据，香气、滋味、叶底与最终等级由评茶人员复核。"
    )


@dataclass
class TimerConfig:
    water_wait_seconds: int = 120    # 等待取水结束：默认 2 分钟
    steep_wait_seconds: int = 180    # 静泡等待：默认 3 分钟


@dataclass
class AIConfig:
    api_base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
    timeout_seconds: int = 30
    temperature: float = 0.3


@dataclass
class VisionAIConfig:
    """原茶 YOLO/AR 物体识别与 RM75 D405 取水断流视觉检测配置（插件式，可独立开关）。"""
    # 1. 原茶 YOLO / 通用 AR 物体识别
    enable_raw_yolo_ar: bool = True
    yolo_model_path: str = ""                 # 留空使用内置通用茶球识别；填入 .onnx 或 .pt 自动切换 YOLO 推理
    yolo_conf_threshold: float = 0.35         # 置信度阈值
    yolo_class_names: str = "茶球,碎片,茶梗,茶盘"  # ONNX 模型类别名映射（逗号分隔）

    # 2. 取水断流 AI/AR 视觉检测（默认绑定 RM75 腕部 D405）
    enable_water_cutoff_detect: bool = True
    water_camera_role: str = "wrist_rm75"     # 默认 RM75 腕部 D405 盯热水器出水口
    water_roi: List[float] = field(default_factory=lambda: [0.28, 0.16, 0.44, 0.66])  # 归一化 [x, y, w, h]
    water_min_guard_s: float = 4.0            # 点击取水后最小安全保护时长(秒)，防未出水误判
    water_flow_threshold: float = 18.0        # 判定存在水流的强度阈值 (0~100)
    water_stop_confirm_s: float = 3.0         # 连续无水流确认断流时长(秒)，防残滴/水花波动误判
    water_yolo_class: str = ""                # 可选：若自定义 YOLO 模型含水流类别(如 water_stream)则融合判定


@dataclass
class SampleDef:
    sample_id: str
    label: str
    is_reference: bool = False


@dataclass
class AppConfig:
    arm: ArmConfig = field(default_factory=ArmConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    timer: TimerConfig = field(default_factory=TimerConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    vision_ai: VisionAIConfig = field(default_factory=VisionAIConfig)
    samples: List[SampleDef] = field(
        default_factory=lambda: [
            SampleDef("R", "成交样 (R)", True),
            SampleDef("A", "生产样 A", False),
            SampleDef("B", "生产样 B", False),
        ]
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        cfg = cls()
        if "arm" in data:
            cfg.arm = ArmConfig(**{k: v for k, v in data["arm"].items() if k in ArmConfig.__dataclass_fields__})
        if "camera" in data:
            cfg.camera = CameraConfig(**{k: v for k, v in data["camera"].items() if k in CameraConfig.__dataclass_fields__})
        if "rules" in data:
            cfg.rules = RulesConfig(**{k: v for k, v in data["rules"].items() if k in RulesConfig.__dataclass_fields__})
        if "timer" in data:
            cfg.timer = TimerConfig(**{k: v for k, v in data["timer"].items() if k in TimerConfig.__dataclass_fields__})
        if "ai" in data:
            cfg.ai = AIConfig(**{k: v for k, v in data["ai"].items() if k in AIConfig.__dataclass_fields__})
        if "vision_ai" in data:
            cfg.vision_ai = VisionAIConfig(
                **{k: v for k, v in data["vision_ai"].items() if k in VisionAIConfig.__dataclass_fields__}
            )
        if "samples" in data and isinstance(data["samples"], list) and data["samples"]:
            cfg.samples = [
                SampleDef(**{k: v for k, v in s.items() if k in SampleDef.__dataclass_fields__})
                for s in data["samples"]
            ]
        return cfg


class ConfigManager:
    """负责加载、保存应用配置以及管理数据目录。"""

    def __init__(self, data_dir: Path | str | None = None):
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.captures_dir = self.data_dir / "captures"
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.records_dir = self.data_dir / "records"
        self.records_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = self.data_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "app_config.json"
        self.trajectories_path = self.data_dir / "trajectories.json"
        self.bindings_path = self.data_dir / "bindings.json"
        self.config = self.load()

    def load(self) -> AppConfig:
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                return AppConfig.from_dict(raw)
            except Exception:
                return AppConfig()
        cfg = AppConfig()
        self.save(cfg)
        return cfg

    def save(self, cfg: AppConfig | None = None) -> None:
        if cfg is not None:
            self.config = cfg
        self.config_path.write_text(
            json.dumps(self.config.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
