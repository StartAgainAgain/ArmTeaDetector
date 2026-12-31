# 珠茶智能辅助审评机器人系统 — Windows 平台交接与部署文档

> **交接对象**：Windows 平台 Antigravity 开发/部署代理及现场工程师  
> **文档日期**：2026-12-31  
> **源开发平台**：Ubuntu Linux (Python 3.10.12)  
> **目标部署平台**：Windows 10 / 11 (64-bit, Python 3.10+)  
> **目录规范**：`Doc/` 存放所有文档，`src/` 存放所有源码（`src/ros2_rm_robot/` 为原始参考包，**主系统全部位于 `src/tea_review_robot/`**，不依赖 ROS2）

---

## 1. 项目概览与核心目标

本项目为"珠茶智能辅助审评机器人"比赛及教学实训软件系统，围绕精制珠茶交货对样（成交参照样 `R` 与盲样 `A / B / C` 对比），通过**双臂协同制样 + 6 路视觉监控与特征分析 + DeepSeek 文本 AI 审评 + 可选人工复核**，完整落地 [农商贸.docx](file:///home/ligx/workspace/NSMSchoolMatch2/Doc/农商贸.docx) 中的 UML 业务流程与 [需求规格说明书.md](file:///home/ligx/workspace/NSMSchoolMatch2/Doc/需求规格说明书.md)。

- **架构特点**：纯 Python + **QtPy** 双窗口分屏应用（控制终端 + 智慧屏展示端），**不依赖 ROS2**，机械臂走睿尔曼官方 Python SDK（TCP 直连），摄像头走 `pyrealsense2` + `OpenCV`。
- **核心设计原则**：严守 UML 流程图，界面清爽不堆砌，所有硬件层均带 **Mock 模拟模式** 与自动化单元测试（4/4 通过）。

---

## 2. 最新硬件拓扑与实机验证参数（非常重要）

> 以下参数均已在 Linux 实机联调通过，迁移至 Windows 后硬件接线、IP、从站 ID 与寄存器协议**完全一致**。

### 2.1 双机械臂与末端执行器（均通过交换机网口 TCP 直连）

| 编号 | 型号与自由度 | IP 与端口 | 控制器代数 | 末端执行器 | 末端供电与协议 | 已验证 Modbus 参数 |
| --- | --- | --- | --- | --- | --- | --- |
| **1 号臂 (`arm1`)** | 睿尔曼 **RM65**（6 轴） | `192.168.1.18:8080` | **三代控制器** | **傲意灵巧手 RH-A001**（6 自由度） | 末端 6 芯航插 **24V** (`rm_set_tool_voltage(3)`), RS485 Modbus RTU (`port=1, 115200, 8N1`) | **Slave ID = `2`**；协议版本 `1000=256 (v1.0)`，固件 `1001=769 (v3.1)`；力阈值 `1115~1120`，速度 `1125~1130`，目标位置 `1135~1140` (`0~65535` 映射为软件 `0~1000`)，实时反馈 `1145~1150` |
| **2 号臂 (`arm2`)** | 睿尔曼 **RM75**（7 轴） | `192.168.1.19:8080` | **三代控制器** | **知行夹爪**（90D/CTAG2F90） | 末端 6 芯航插 **24V** (`rm_set_tool_voltage(3)`), RS485 Modbus RTU (`port=1, 115200, 8N1`) | **Slave ID = `1`**；初始化 `0x0100=1`，目标开合度 `0x0103` (`0`闭~`1000`开)，速度 `0x0104` (`1~100`)，力度 `0x0105` (`1~100`)，触发 `0x0108=1`，状态 `0x0606` (`0`=静止)，反馈位置 `0x060D` |

- **热水器**：桌面定量热水器，无电控通信接口，由 2 号臂 RM75 执行绑定轨迹物理点击取水键。
- **双臂职责分工**：
  - **RM65（1 号臂）**：识码 → 投茶 → 取茶杯放至交界处 → 回初始位（安全互锁）；
  - **RM75（2 号臂）**：交界处取杯放至热水器 → 点击热水器取水 → 等取水（当前配置 90s）→ 移杯至静泡区 → 静泡（180s）→ 移杯至观察区 → **自动回初始位**（让出观察区镜头）。

### 2.2 六路混合摄像头（4 路 USB + 2 路 RealSense D405）

| 角色枚举 (`CameraRole`) | 类型 | 当前实机绑定值（Linux） | 用途 |
| --- | --- | --- | --- |
| `RAW` | USB 摄像头 | `/dev/video0` *(Win 需重扫)* | 01 台原茶拍摄、颗粒/碎片/圆整度/色泽/净度分析 |
| `BREW1` | USB 摄像头 | `/dev/video2` *(Win 需重扫)* | 04 台成品茶汤主视角拍摄、CIE Lab / $\Delta E^*_{ab}$ / 叶底分析 |
| `BREW2` | USB 摄像头 | `/dev/video20` *(Win 需重扫)* | 04 台成品茶汤副视角同步拍摄归档 |
| `OVERVIEW` | USB 摄像头 | `/dev/video22` *(Win 需重扫)* | 赛场/工作台全局场景展示 |
| `WRIST_RM65` | **RealSense D405** | SN: `352122274011` *(跨平台不变)* | 装在 RM65 腕部（不做运动学绑定），实时预览 + 二维码/条码自动识别 + 手动拍照 |
| `WRIST_RM75` | **RealSense D405** | SN: `262622271744` *(跨平台不变)* | 装在 RM75 腕部，实时画面监控 |

---

## 3. 代码目录结构与核心模块说明

```text
NSMSchoolMatch2/
├── Doc/
│   ├── 农商贸.docx                             # 原始工程补充需求与 UML 流程图
│   ├── 珠茶智能辅助审评机器人比赛项目方案说明书.docx  # 比赛场景说明书
│   ├── 需求规格说明书.md                        # 已确认的完整需求基线 (v1.1)
│   └── Windows平台交接与部署文档.md             # 本文档
└── src/
    ├── run_tea_review.py                       # 快捷启动入口（推荐直接运行此文件）
    └── tea_review_robot/
        ├── main.py                             # 应用入口：初始化各模块、自动连接双臂、双屏分配显示 UI
        ├── requirements.txt                    # Python 依赖清单
        ├── config/
        │   ├── models.py                       # 数据模型：ArmId, EndEffectorType, CameraRole, TrajectoryStep(臂+末端一体化), TeaSampleRecord 等
        │   └── settings.py                     # AppConfig 与 ConfigManager（JSON 持久化）
        ├── robot/
        │   ├── arm_driver.py                   # RealManArmDriver (RM65/RM75 + RH-A001 + 知行夹爪 Modbus RTU) & MockArmDriver
        │   └── trajectory_manager.py           # 双模式拖拽录制（连续采样+关键路点）、调速、命名管理、操作绑定/解绑、阻塞回放
        ├── vision/
        │   ├── camera_manager.py               # 6 路混合相机管理（4 USB MJPG + 2 D405 pyrealsense2 + Mock）★Windows 适配重点
        │   ├── barcode_scanner.py              # OpenCV 内置 QRCodeDetector & BarcodeDetector（兼容 pyzbar）
        │   └── tea_analyzer.py                 # OpenCV 干茶(形状/色泽/整碎/净度) + 茶汤(Lab/ΔE*ab/叶底) 特征提取
        ├── ai/
        │   └── deepseek_reviewer.py            # DeepSeek 文本 API 客户端（方案A：特征+规则→国标评语；无网自动本地降级）
        ├── workflow/
        │   └── controller.py                   # UML 状态机、双臂互锁、倒计时（支持跳过）、手动评审读写、归档
        ├── ui/
        │   ├── styles.py                       # 控制端浅色工程主题 + 智慧屏深色高对比主题（已内置 Microsoft YaHei）
        │   ├── control_window.py               # 控制终端：流程引导卡、路径示教与绑定（6指滑块+手势增删改+臂速调节）、规则与6路相机配置
        │   ├── display_window.py               # 智慧屏：5段步骤条、2×3六路实时视频、原茶/茶汤定格分析、AI报告、动态列对照表（含待评审/已评审弹窗）
        │   └── manual_review_dialog.py         # 独立可选的人工评审弹窗（查看/修改/保存/清除）
        ├── tests/
        │   └── test_core.py                    # 4 组自动化单元测试 + 离线 QtPy 端到端测试
        └── data/
            ├── app_config.json                 # 当前实机配置（含手势预设、采样规则、DeepSeek API Key 请妥善保管）
            ├── trajectories.json               # 已录制的命名轨迹库（__HOME_ARM1__, __HOME_ARM2__, R投茶, R茶样取杯放交接处）
            ├── bindings.json                   # 当前全局与 R/A/B 茶样的操作绑定映射
            ├── captures/                       # 历史采图与标注图归档
            └── records/                        # 历史轮次 JSON 档案
```

---

## 4. Windows 平台迁移与适配清单（给 Windows Antigravity 的核心任务）

本项目约 **95% 的代码天然跨平台**（QtPy/PyQt5、Robotic-Arm SDK、pyrealsense2、OpenCV、requests、JSON 配置均原生支持 Windows）。**唯一必须做 Windows 适配的模块是 USB 摄像头枚举与打开后端**。

### 4.1 必改项：`vision/camera_manager.py` 的 USB 摄像头 Windows 适配

当前 `src/tea_review_robot/vision/camera_manager.py` 中有两处 Linux V4L2 代码：
1. **`list_connected_usb_cameras()`（第 36–63 行）**：
   - Linux 实现扫描 `/dev/video*` 并读 `/sys/class/video4linux/videoX/name` 来排除 RealSense 节点。
   - **Windows 适配方案**：
     - 检测 `sys.platform.startswith("win")`（保留原有 Linux 分支实现双平台兼容）；
     - 在 Windows 上使用 **`cv2.VideoCapture(idx, cv2.CAP_DSHOW)`** 遍历索引 `0..15`；
     - 推荐安装轻量库 `pygrabber`（或通过 PowerShell / DirectShow 枚举 `FilterGraph().get_input_devices()`）获取每个索引对应的设备名称，**过滤掉名称包含 `RealSense` 的节点**，其余可用设备返回 `{"device": str(idx), "name": hw_name}`。
2. **`SingleCameraWorker._run_usb_loop()`（第 204–215 行）**：
   - Linux 使用 `cv2.VideoCapture(src, cv2.CAP_V4L2)`。
   - **Windows 适配方案**：
     - 在 Windows 上改为 `cv2.VideoCapture(src, cv2.CAP_DSHOW)`（若失败回退 `cv2.CAP_MSMF` 或默认后端）；
     - 保留 `cv2.CAP_PROP_FOURCC = MJPG` 设置（4 路 USB 摄像头同开非常关键！），以及 `width=640, height=480, fps=15`。
3. **重绑 4 路 USB 设备号**：
   - Linux 的 `app_config.json` 中存的是 `/dev/video0` 等路径；迁移到 Windows 后，打开 **「规则与系统配置 → 6 路摄像头配置」**，点击 **「🔍 扫描 USB 摄像头」** 重新选择 4 路 USB 索引（如 `0 / 1 / 2 / 3`）并保存即可。
   - **2 路 D405 序列号（`352122274011`、`262622271744`）跨平台完全一致，无需修改**。

### 4.2 Windows 环境安装与部署步骤

1. **Python 环境**：
   - 安装官方 64 位 **Python 3.10 或 3.11**（避免使用 Windows Store 的 `python` 存根，建议创建独立 `venv`）。
   - 安装依赖：
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     pip install -r src\tea_review_robot\requirements.txt
     pip install pygrabber   # 推荐：用于 Windows DirectShow 枚举 USB 摄像头名称并过滤 D405
     ```
   - 若 `pyrealsense2` 检测不到 D405，安装官方 **Intel RealSense SDK 2.0 (Windows Installer)** 并确保 2 台 D405 均接在 **USB 3.0（蓝色接口）** 上。
2. **网络配置（连接交换机与双臂）**：
   - 将 Windows 工控机有线网卡设为静态 IP：`192.168.1.100`，子网掩码 `255.255.255.0`；
   - 测试连通性：`ping 192.168.1.18`（RM65）与 `ping 192.168.1.19`（RM75）；
   - 如 Windows 防火墙弹窗，允许 `python.exe` 访问专用网络。
3. **高 DPI 与双屏适配检查**：
   - 若 Windows 笔记本/智慧屏开启了 125% / 150% 缩放，建议在 `main.py` 创建 `QApplication` 前加上：
     ```python
     QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
     QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
     ```
   - 接入智慧屏（扩展模式）后，程序会自动把 `DisplayWindow` 移至副屏，按 `F11` 全屏展示。
4. **验证与启动**：
   ```powershell
   # 1. 运行自动化测试（离线 Mock 全流程 + QtPy 双窗口验证）
   $env:QT_QPA_PLATFORM="offscreen"
   python -m unittest discover -s src\tea_review_robot\tests -v

   # 2. 启动正式程序
   python src\run_tea_review.py
   ```

---

## 5. 实机踩坑记录与防回归红线（Windows 开发必读）

以下问题均在实机调试中踩过并已彻底修复，后续在 Windows 上二次开发时**切勿回退或破坏**：

1. **必须使用三代控制器 Modbus 接口**：
   - 两台机械臂均为**三代控制器**，调用四代接口 `rm_read_modbus_rtu_*` 会返回错误码 `-4`。必须继续使用 `rm_set_modbus_mode(1, 115200, 2)` + `rm_read_holding_registers` / `rm_write_single_register`（已在 `arm_driver.py` 封装好）。
2. **禁止在 Qt 主线程阻塞等待机械臂锁**：
   - `rm_movej(..., block=1)` 和末端阻塞等待期间会持有 `self._lock` 长达数秒；UI 定时刷新**必须**调用 `get_joint_degrees(non_blocking=True)`（且仅在「路径示教与绑定」页签轮询），否则会导致界面假死无响应。
3. **一体化路点必须真阻塞等待末端到位**：
   - 每个 `JOINT_MOVE` 路点执行顺序固定为：**机械臂 `MoveJ` 到位 → 末端（傲意灵巧手轮询 `1145~1150` / 知行夹爪轮询 `0x0606` & `0x060D`）真正到位或夹紧稳态 → 再走下一路点**，切勿改回固定 `time.sleep(0.6)`。
4. **RM65 并发 TCP 连接数限制**：
   - RM65 控制器并发 TCP 客户端数非常有限（约 2–3 个），异常退出后若后台残留 `python.exe` 占用 `192.168.1.18:8080`，会导致新启动报 `[rm_create_robot_arm] socket connect err!`。Windows 调试前可用任务管理器或 `netstat -ano | findstr 8080` 排查残留连接。
5. **RM65 `4109` 碰撞保护**：
   - 放杯落位若略压桌面会触发 `4109 (0x100D)` 碰撞保护并锁定后续所有 `MoveJ`；`arm_driver.py` 已自动解析 `4109` 并中文提示，点击顶部 **「清报错」** 即可解除，同时可通过「关键路点 → 臂速%」或「已保存轨迹库 → 调整臂速」降低放杯速度。
6. **API Key 安全提醒**：
   - `src/tea_review_robot/data/app_config.json` 中已存有 DeepSeek API Key，打包或提交至公共仓库前请注意脱敏。

---

## 6. 当前已完成功能清单与后续建议

- [x] RM65 (6轴) + 傲意灵巧手 RH-A001（6 指滑块实时跟随 + 快捷手势新建/编辑/改名/删除 + 阻塞到位）
- [x] RM75 (7轴) + 知行夹爪（0~1000 开合度 + 阻塞到位 + 观察区放杯后自动回初始位）
- [x] 双模式拖拽轨迹录制（连续采样 + 关键路点一体化录制）、逐点/批量臂速调节、命名管理与按茶样/全局绑定解绑
- [x] 6 路混合摄像头（4 USB + 2 D405）、智慧屏 2×3 六路实时监控 + 原茶/茶汤定格分析
- [x] 本地 OpenCV 视觉分析（形状、色泽、整碎、净度、汤色 Lab/$\Delta E^*_{ab}$、叶底）+ DeepSeek 文本 API 审评（含离线降级）
- [x] 智慧屏动态列茶样对照汇总表（联动勾选的检测规则）+ 独立可选弹窗式人工评审（`待评审` ↔ `已评审`）
- [ ] **Windows 平台待办**：按第 4.1 节完成 `camera_manager.py` 的 `CAP_DSHOW` / USB 枚举适配，并在 Windows 实机重新扫描绑定 4 路 USB 摄像头及验证 6 路同开帧率与高 DPI 缩放。
