"""腕部识码相机二维码 / 条形码自动识别模块（基于 OpenCV 内置检测器，兼容 pyzbar）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class CodeDetection:
    code_type: str  # "QR" 或 "BARCODE"
    data: str
    points: Optional[np.ndarray] = None


class BarcodeScanner:
    """支持 QR 二维码与 1D 条形码的实时识别与画面标注。"""

    def __init__(self):
        self._qr_detector = cv2.QRCodeDetector()
        self._barcode_detector = None
        if hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"):
            try:
                self._barcode_detector = cv2.barcode.BarcodeDetector()
            except Exception:
                self._barcode_detector = None

        self._pyzbar = None
        try:
            from pyzbar import pyzbar  # type: ignore
            self._pyzbar = pyzbar
        except Exception:
            self._pyzbar = None

    def scan(self, frame_bgr: np.ndarray, draw: bool = True) -> Tuple[List[CodeDetection], np.ndarray]:
        if frame_bgr is None or frame_bgr.size == 0:
            return [], frame_bgr

        detections: List[CodeDetection] = []
        seen_data = set()

        # 1. 若安装了 pyzbar，优先一次扫描全部 QR + 条形码
        if self._pyzbar is not None:
            try:
                for obj in self._pyzbar.decode(frame_bgr):
                    text = obj.data.decode("utf-8", errors="ignore").strip()
                    if text and text not in seen_data:
                        seen_data.add(text)
                        pts = np.array([(p.x, p.y) for p in obj.polygon], dtype=np.int32) if obj.polygon else None
                        ctype = "QR" if obj.type == "QRCODE" else f"BARCODE({obj.type})"
                        detections.append(CodeDetection(ctype, text, pts))
            except Exception:
                pass

        # 2. OpenCV QRCodeDetector
        try:
            ok, decoded_list, pts_list, _ = self._qr_detector.detectAndDecodeMulti(frame_bgr)
            if ok and decoded_list is not None:
                for idx, text in enumerate(decoded_list):
                    text = (text or "").strip()
                    if text and text not in seen_data:
                        seen_data.add(text)
                        pts = pts_list[idx].astype(np.int32) if pts_list is not None and idx < len(pts_list) else None
                        detections.append(CodeDetection("QR", text, pts))
        except Exception:
            try:
                text, pts, _ = self._qr_detector.detectAndDecode(frame_bgr)
                text = (text or "").strip()
                if text and text not in seen_data:
                    seen_data.add(text)
                    pts_arr = pts[0].astype(np.int32) if pts is not None else None
                    detections.append(CodeDetection("QR", text, pts_arr))
            except Exception:
                pass

        # 3. OpenCV BarcodeDetector
        if self._barcode_detector is not None:
            try:
                ok, decoded_info, decoded_type, pts = self._barcode_detector.detectAndDecodeWithType(frame_bgr)
                if ok and decoded_info:
                    for idx, text in enumerate(decoded_info):
                        text = (text or "").strip()
                        if text and text not in seen_data:
                            seen_data.add(text)
                            btype = decoded_type[idx] if decoded_type and idx < len(decoded_type) else "BARCODE"
                            pts_arr = pts[idx].astype(np.int32) if pts is not None and idx < len(pts) else None
                            detections.append(CodeDetection(str(btype), text, pts_arr))
            except Exception:
                pass

        out_img = frame_bgr.copy() if draw else frame_bgr
        if draw and detections:
            for det in detections:
                if det.points is not None and len(det.points) >= 4:
                    cv2.polylines(out_img, [det.points.reshape(-1, 1, 2)], True, (0, 230, 118), 2)
                    x, y = int(det.points[0][0]), max(20, int(det.points[0][1]) - 8)
                else:
                    x, y = 16, 36
                label = f"[{det.code_type}] {det.data}"
                cv2.putText(out_img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 118), 2, cv2.LINE_AA)

        return detections, out_img
