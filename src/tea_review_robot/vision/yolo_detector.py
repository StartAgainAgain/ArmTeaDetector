"""原茶阶段 YOLO (.onnx / .pt) 与内置通用茶球 AR 物体识别引擎（异步推理 + 科幻 AR 叠层绘制）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import math
import threading
import time
import cv2
import numpy as np

from tea_review_robot.config.settings import VisionAIConfig


@dataclass
class YoloDetection:
    """单个物体检测框（坐标基于源图像像素空间）。"""
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    is_target: bool = True           # 是否为主关注目标（如茶球）


class TeaYoloARDetector:
    """无侵入异步物体识别器：支持 YOLOv8/v11 .onnx (OpenCV DNN)、.pt (Ultralytics) 及内置通用茶球检测。"""

    def __init__(self, cfg: Optional[VisionAIConfig] = None):
        self.cfg = cfg or VisionAIConfig()
        self._lock = threading.Lock()
        self._net = None            # OpenCV DNN ONNX net
        self._pt_model = None       # Ultralytics YOLO model
        self._engine_name = "通用茶球AR"
        self._class_names: List[str] = ["茶球", "碎片", "茶梗", "茶盘"]

        # 异步推理缓存
        self._latest_dets: List[YoloDetection] = []
        self._latest_src_size: Tuple[int, int] = (640, 480)
        self._latest_ts: float = 0.0
        self._infer_busy = False
        self._last_submit_ts: float = 0.0

        self.configure(self.cfg)

    @property
    def engine_name(self) -> str:
        return self._engine_name

    def configure(self, cfg: VisionAIConfig) -> Tuple[bool, str]:
        """根据配置加载 .onnx / .pt YOLO 模型，留空或失败时自动回退内置通用茶球识别。"""
        with self._lock:
            self.cfg = cfg
            self._net = None
            self._pt_model = None
            raw_names = [s.strip() for s in (cfg.yolo_class_names or "").replace("，", ",").split(",") if s.strip()]
            self._class_names = raw_names or ["茶球", "碎片", "茶梗", "茶盘"]

            model_str = (cfg.yolo_model_path or "").strip()
            if not model_str:
                self._engine_name = "通用茶球AR"
                return True, "原茶 AR 识别已切换为内置通用茶球检测模型"

            mpath = Path(model_str)
            if not mpath.exists():
                self._engine_name = "通用茶球AR(模型未找到)"
                return False, f"YOLO 模型文件不存在：{model_str}，已自动回退通用模型"

            suffix = mpath.suffix.lower()
            if suffix == ".onnx":
                try:
                    net = cv2.dnn.readNetFromONNX(str(mpath))
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    self._net = net
                    self._engine_name = f"YOLO-ONNX({mpath.stem})"
                    return True, f"已加载 YOLO ONNX 模型：{mpath.name}"
                except Exception as exc:
                    self._engine_name = "通用茶球AR(ONNX异常)"
                    return False, f"加载 ONNX 失败({exc})，已回退通用模型"

            if suffix == ".pt":
                try:
                    from ultralytics import YOLO  # type: ignore

                    model = YOLO(str(mpath))
                    self._pt_model = model
                    names = getattr(model, "names", None)
                    if isinstance(names, dict) and names:
                        self._class_names = [str(names[k]) for k in sorted(names.keys())]
                    self._engine_name = f"YOLO-PT({mpath.stem})"
                    return True, f"已加载 Ultralytics YOLO 模型：{mpath.name}"
                except Exception as exc:
                    self._engine_name = "通用茶球AR(需ultralytics)"
                    return False, f"加载 .pt 失败({exc})，建议导出为 .onnx 或安装 ultralytics，已回退通用模型"

            self._engine_name = "通用茶球AR"
            return False, f"不支持的模型格式 {suffix}（请使用 .onnx 或 .pt），已回退通用模型"

    # ------------------------------------------------------------------
    # 异步提交与读取（零阻塞 Qt 主线程）
    # ------------------------------------------------------------------
    def submit_frame(self, frame_bgr: np.ndarray, min_interval_s: float = 0.14) -> None:
        if frame_bgr is None or frame_bgr.size == 0 or not self.cfg.enable_raw_yolo_ar:
            return
        now = time.monotonic()
        with self._lock:
            if self._infer_busy or (now - self._last_submit_ts) < min_interval_s:
                return
            self._infer_busy = True
            self._last_submit_ts = now

        frame_copy = frame_bgr.copy()

        def _worker():
            try:
                dets = self.detect_sync(frame_copy)
                h, w = frame_copy.shape[:2]
                with self._lock:
                    self._latest_dets = dets
                    self._latest_src_size = (w, h)
                    self._latest_ts = time.monotonic()
            except Exception:
                pass
            finally:
                with self._lock:
                    self._infer_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def get_snapshot(self) -> Tuple[List[YoloDetection], Tuple[int, int], str]:
        with self._lock:
            return list(self._latest_dets), self._latest_src_size, self._engine_name

    # ------------------------------------------------------------------
    # 同步推理（支持 Ultralytics .pt / OpenCV DNN .onnx / 内置通用茶球检测）
    # ------------------------------------------------------------------
    def detect_sync(self, frame_bgr: np.ndarray) -> List[YoloDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        conf_th = float(self.cfg.yolo_conf_threshold)

        with self._lock:
            pt_model = self._pt_model
            onnx_net = self._net
            class_names = list(self._class_names)

        if pt_model is not None:
            return self._infer_ultralytics(pt_model, frame_bgr, conf_th, class_names)
        if onnx_net is not None:
            return self._infer_onnx(onnx_net, frame_bgr, conf_th, class_names)
        return self._infer_builtin_tea_balls(frame_bgr, conf_th)

    def _infer_ultralytics(
        self, model, frame_bgr: np.ndarray, conf_th: float, class_names: List[str]
    ) -> List[YoloDetection]:
        dets: List[YoloDetection] = []
        results = model.predict(frame_bgr, conf=conf_th, verbose=False)
        if not results:
            return dets
        boxes = results[0].boxes
        if boxes is None:
            return dets
        for b in boxes:
            xyxy = b.xyxy[0].cpu().numpy().astype(int)
            conf = float(b.conf[0].item())
            cls_id = int(b.cls[0].item())
            lbl = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"obj_{cls_id}"
            is_target = any(k in lbl.lower() for k in ("茶球", "tea", "ball", "珠茶")) or cls_id == 0
            dets.append(YoloDetection(lbl, conf, (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])), is_target))
        return dets[:25]

    def _infer_onnx(
        self, net, frame_bgr: np.ndarray, conf_th: float, class_names: List[str]
    ) -> List[YoloDetection]:
        """通用 YOLOv8/v11 (1, 4+nc, N) 与 YOLOv5 (1, N, 5+nc) ONNX OpenCV DNN 推理。"""
        h, w = frame_bgr.shape[:2]
        inp_size = 640
        # Letterbox 等比缩放防变形
        scale = min(inp_size / float(w), inp_size / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame_bgr, (nw, nh))
        pad_x = (inp_size - nw) // 2
        pad_y = (inp_size - nh) // 2
        canvas = np.full((inp_size, inp_size, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (inp_size, inp_size), swapRB=True, crop=False)
        net.setInput(blob)
        out = net.forward()
        if isinstance(out, (list, tuple)):
            out = out[0]
        arr = np.squeeze(out)
        if arr.ndim != 2:
            return []

        # 自动判断 YOLOv8/v11 (4+nc, N) 还是 YOLOv5 (N, 5+nc)
        is_v8 = arr.shape[0] < arr.shape[1] and arr.shape[0] <= 128
        if is_v8:
            arr = arr.T  # -> (N, 4+nc)
            scores_mat = arr[:, 4:]
            cls_ids = np.argmax(scores_mat, axis=1)
            confs = scores_mat[np.arange(len(arr)), cls_ids]
        else:
            obj_conf = arr[:, 4]
            scores_mat = arr[:, 5:] * obj_conf[:, None]
            cls_ids = np.argmax(scores_mat, axis=1)
            confs = scores_mat[np.arange(len(arr)), cls_ids]

        mask = confs >= conf_th
        if not np.any(mask):
            return []

        filt = arr[mask]
        filt_confs = confs[mask]
        filt_cls = cls_ids[mask]

        boxes_xywh = []
        for row in filt:
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x1 = int(max(0, min(w - 1, (cx - bw * 0.5 - pad_x) / scale)))
            y1 = int(max(0, min(h - 1, (cy - bh * 0.5 - pad_y) / scale)))
            x2 = int(max(0, min(w - 1, (cx + bw * 0.5 - pad_x) / scale)))
            y2 = int(max(0, min(h - 1, (cy + bh * 0.5 - pad_y) / scale)))
            boxes_xywh.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])

        indices = cv2.dnn.NMSBoxes(boxes_xywh, filt_confs.tolist(), conf_th, 0.45)
        dets: List[YoloDetection] = []
        if len(indices) > 0:
            for idx in np.array(indices).flatten()[:25]:
                bx, by, bw, bh = boxes_xywh[int(idx)]
                cid = int(filt_cls[int(idx)])
                lbl = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
                is_target = any(k in lbl.lower() for k in ("茶球", "tea", "ball", "珠茶")) or cid == 0
                dets.append(YoloDetection(lbl, float(filt_confs[int(idx)]), (bx, by, bx + bw, by + bh), is_target))
        return dets

    def _infer_builtin_tea_balls(self, frame_bgr: np.ndarray, conf_th: float) -> List[YoloDetection]:
        """内置通用珠茶茶球/碎片 AR 检测器（无需提前训练权重，开箱即展示实时 AR 框选与茶球提示）。"""
        h, w = frame_bgr.shape[:2]
        mx, my = int(w * 0.08), int(h * 0.10)
        roi = frame_bgr[my : h - my, mx : w - mx]
        if roi.size == 0:
            return []

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if 24.0 <= cv2.contourArea(c) <= (roi.shape[0] * roi.shape[1] * 0.18)]
        if not valid:
            return []

        areas = np.array([cv2.contourArea(c) for c in valid], dtype=np.float64)
        p60 = float(np.percentile(areas, 60))
        frag_thresh = max(85.0, min(180.0, p60 * 0.42))

        # 优先选取最典型、最圆整的前 14 粒「茶球」+ 前 4 粒「碎片」，避免画面框太密遮挡原图
        balls: List[YoloDetection] = []
        frags: List[YoloDetection] = []
        for c, area in zip(valid, areas):
            x, y, bw, bh = cv2.boundingRect(c)
            perim = cv2.arcLength(c, True)
            rnd = min(1.0, 4.0 * math.pi * area / (perim * perim)) if perim > 1e-3 else 0.0
            aspect = min(bw, bh) / max(1.0, float(max(bw, bh)))
            box = (mx + x - 2, my + y - 2, mx + x + bw + 2, my + y + bh + 2)
            if area >= frag_thresh and rnd >= 0.45:
                conf = min(0.98, max(0.55, 0.58 + rnd * 0.28 + aspect * 0.12))
                if conf >= conf_th:
                    balls.append(YoloDetection("茶球", round(conf, 2), box, is_target=True))
            elif area < frag_thresh:
                conf = min(0.92, max(0.52, 0.68 - area / max(100.0, frag_thresh) * 0.12))
                if conf >= conf_th:
                    frags.append(YoloDetection("碎片", round(conf, 2), box, is_target=False))

        balls.sort(key=lambda d: d.confidence, reverse=True)
        frags.sort(key=lambda d: d.confidence, reverse=True)
        return balls[:12] + frags[:4]


def draw_yolo_ar_on_pixmap(
    pix,
    src_size: Tuple[int, int],
    detections: List[YoloDetection],
    engine_label: str,
):
    """使用 Qt QPainter 在 QPixmap 上绘制高清抗锯齿中文 AR 科幻识别框与茶球锁定浮标。"""
    from qtpy.QtCore import QPointF, QRectF, Qt
    from qtpy.QtGui import QColor, QFont, QPainter, QPen

    if pix is None or pix.isNull():
        return pix
    src_w, src_h = max(1, src_size[0]), max(1, src_size[1])
    pw, ph = pix.width(), pix.height()
    sx, sy = pw / float(src_w), ph / float(src_h)

    out = pix.copy()
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing, True)

    target_cnt = sum(1 for d in detections if d.is_target)
    other_cnt = len(detections) - target_cnt

    # 绘制简洁科幻 AR 瞄准锁定框（不遮挡小缩略图，文字计数由外部 HUD 标题徽章展示）
    for det in detections:
        x1 = max(2.0, det.bbox[0] * sx)
        y1 = max(2.0, det.bbox[1] * sy)
        x2 = min(pw - 2.0, det.bbox[2] * sx)
        y2 = min(ph - 2.0, det.bbox[3] * sy)
        bw, bh = x2 - x1, y2 - y1
        if bw < 5 or bh < 5:
            continue

        col = QColor("#00FF9D") if det.is_target else QColor("#FFAE00")
        cl = max(3.5, min(9.0, min(bw, bh) * 0.38))

        p.fillRect(QRectF(x1, y1, bw, bh), QColor(col.red(), col.green(), col.blue(), 32))
        p.setPen(QPen(col, 1.5))
        p.drawLine(QPointF(x1, y1 + cl), QPointF(x1, y1))
        p.drawLine(QPointF(x1, y1), QPointF(x1 + cl, y1))
        p.drawLine(QPointF(x2 - cl, y1), QPointF(x2, y1))
        p.drawLine(QPointF(x2, y1), QPointF(x2, y1 + cl))
        p.drawLine(QPointF(x1, y2 - cl), QPointF(x1, y2))
        p.drawLine(QPointF(x1, y2), QPointF(x1 + cl, y2))
        p.drawLine(QPointF(x2 - cl, y2), QPointF(x2, y2))
        p.drawLine(QPointF(x2, y2), QPointF(x2, y2 - cl))

    p.end()
    return out
