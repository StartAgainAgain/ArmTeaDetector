"""本地 OpenCV 视觉特征提取：干茶形态/碎片占比分析 + 茶汤 CIE L*a*b* 与相对色差 ΔE*ab 计算。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import math
import cv2
import numpy as np

from tea_review_robot.config.models import DryTeaFeatures, TeaSoupFeatures


def _cv_lab_to_cie_lab(l_cv: float, a_cv: float, b_cv: float) -> tuple[float, float, float]:
    """OpenCV 8-bit Lab (L:0..255, a:0..255, b:0..255) -> 标准 CIE L*a*b*。"""
    return (l_cv * 100.0 / 255.0, a_cv - 128.0, b_cv - 128.0)


def analyze_dry_tea(
    image_bgr: np.ndarray,
    annotated_save_path: Optional[Path] = None,
) -> DryTeaFeatures:
    """对原茶（干茶）图像进行颗粒分割、疑似碎片面积占比、圆整度与色泽分析。"""
    if image_bgr is None or image_bgr.size == 0:
        return DryTeaFeatures(quality_valid=False, summary="原茶图像为空")

    h, w = image_bgr.shape[:2]
    margin_x, margin_y = int(w * 0.08), int(h * 0.10)
    roi = image_bgr[margin_y : h - margin_y, margin_x : w - margin_x]
    if roi.size == 0:
        roi = image_bgr
        margin_x, margin_y = 0, 0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # 浅色评茶盘背景上的深色珠茶颗粒：反向 Otsu 阈值
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= 12.0]

    annotated = image_bgr.copy()
    cv2.rectangle(annotated, (margin_x, margin_y), (w - margin_x, h - margin_y), (180, 180, 180), 1)

    if not valid_contours:
        if annotated_save_path:
            annotated_save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(annotated_save_path), annotated)
        return DryTeaFeatures(
            quality_valid=False,
            annotated_image_path=str(annotated_save_path) if annotated_save_path else "",
            summary="未检测到有效干茶颗粒，请重摊或重拍",
        )

    areas = np.array([cv2.contourArea(c) for c in valid_contours], dtype=np.float64)
    # 依据面积分布自适应区分完整颗粒与疑似碎片
    p65 = float(np.percentile(areas, 65))
    frag_area_thresh = max(85.0, min(180.0, p65 * 0.42))

    total_tea_area = float(np.sum(areas))
    frag_area = 0.0
    impurity_area = 0.0
    roundness_list = []

    for c, area in zip(valid_contours, areas):
        shifted = c + np.array([[[margin_x, margin_y]]], dtype=np.int32)
        if area < frag_area_thresh:
            frag_area += area
            cv2.drawContours(annotated, [shifted], -1, (0, 80, 255), 2)  # 橙红色标注疑似碎片
        else:
            cv2.drawContours(annotated, [shifted], -1, (46, 204, 113), 1)  # 绿色标注正常颗粒
            perim = cv2.arcLength(c, True)
            if perim > 1e-3:
                rnd = min(1.0, 4.0 * math.pi * area / (perim * perim))
                roundness_list.append(rnd)
                # 极细长异形轮廓（疑似茶梗/杂质）计入净度扣减
                if rnd < 0.25:
                    impurity_area += area

    fragment_ratio_pct = round((frag_area / total_tea_area) * 100.0, 2) if total_tea_area > 0 else 0.0
    avg_roundness = round(float(np.mean(roundness_list)), 3) if roundness_list else 0.0
    cleanliness_pct = round(max(0.0, 100.0 - (impurity_area / total_tea_area) * 100.0), 1) if total_tea_area > 0 else 100.0

    if avg_roundness >= 0.72:
        shape_desc = f"紧结({avg_roundness:.2f})"
    elif avg_roundness >= 0.50:
        shape_desc = f"尚圆({avg_roundness:.2f})"
    else:
        shape_desc = f"略松({avg_roundness:.2f})"

    if cleanliness_pct >= 98.0:
        cleanliness_desc = f"洁净({cleanliness_pct:.0f}%)"
    elif cleanliness_pct >= 94.0:
        cleanliness_desc = f"尚净({cleanliness_pct:.0f}%)"
    else:
        cleanliness_desc = f"含杂({cleanliness_pct:.0f}%)"

    # 计算干茶区域平均 CIE Lab
    lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    tea_pixels = lab_roi[binary > 0]
    if tea_pixels.size > 0:
        l_m, a_m, b_m = _cv_lab_to_cie_lab(
            float(np.mean(tea_pixels[:, 0])),
            float(np.mean(tea_pixels[:, 1])),
            float(np.mean(tea_pixels[:, 2])),
        )
        mean_lab = [round(l_m, 2), round(a_m, 2), round(b_m, 2)]
        if a_m < -2.0 and l_m < 45.0:
            color_desc = f"墨绿(L{l_m:.0f})"
        elif a_m < 0.0:
            color_desc = f"灰绿(L{l_m:.0f})"
        else:
            color_desc = f"黄绿(L{l_m:.0f})"
    else:
        mean_lab = [0.0, 0.0, 0.0]
        color_desc = "--"

    summary = (
        f"检出颗粒 {len(valid_contours)} 粒，疑似碎片占比 {fragment_ratio_pct:.2f}%，"
        f"形状 {shape_desc}，色泽 {color_desc}，净度 {cleanliness_desc}"
    )
    cv2.putText(
        annotated,
        f"Frag: {fragment_ratio_pct:.2f}% | N={len(valid_contours)} | Round={avg_roundness:.2f}",
        (14, h - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 70, 220),
        2,
        cv2.LINE_AA,
    )

    saved_path = ""
    if annotated_save_path is not None:
        annotated_save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(annotated_save_path), annotated)
        saved_path = str(annotated_save_path)

    return DryTeaFeatures(
        fragment_ratio_pct=fragment_ratio_pct,
        particle_count=len(valid_contours),
        avg_roundness=avg_roundness,
        mean_lab=mean_lab,
        shape_desc=shape_desc,
        color_desc=color_desc,
        cleanliness_pct=cleanliness_pct,
        cleanliness_desc=cleanliness_desc,
        quality_valid=True,
        annotated_image_path=saved_path,
        summary=summary,
    )


def analyze_tea_soup(
    image_bgr: np.ndarray,
    annotated_save_path: Optional[Path] = None,
    reference_soup: Optional[TeaSoupFeatures] = None,
) -> TeaSoupFeatures:
    """对成品（原杯茶汤）图像屏蔽反光与浮叶后计算 CIE L*a*b* 及与参照样 R 的相对色差 ΔE*ab。"""
    if image_bgr is None or image_bgr.size == 0:
        return TeaSoupFeatures(quality_valid=False, color_shift_desc="茶汤图像为空")

    h, w = image_bgr.shape[:2]
    cx, cy = w // 2, h // 2
    soup_radius = int(min(w, h) * 0.24)

    # 中心圆形 ROI（避开白瓷杯沿）
    circle_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circle_mask, (cx, cy), soup_radius, 255, -1)

    lab_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab_img[:, :, 0]
    b_ch = lab_img[:, :, 2]

    # 屏蔽高光反光 (L > 245) 与深色叶片 (L < 95)
    leaf_mask = (circle_mask > 0) & (l_ch <= 115)
    valid_mask = (circle_mask > 0) & (l_ch < 245) & (l_ch > 95) & (b_ch > 120)
    total_roi_px = int(np.count_nonzero(circle_mask))
    leaf_px = int(np.count_nonzero(leaf_mask))
    leaf_ratio_pct = round((leaf_px / max(1, total_roi_px)) * 100.0, 1)
    if leaf_px > 20:
        leaf_pix = lab_img[leaf_mask]
        ll_c, la_c, _ = _cv_lab_to_cie_lab(
            float(np.median(leaf_pix[:, 0])),
            float(np.median(leaf_pix[:, 1])),
            float(np.median(leaf_pix[:, 2])),
        )
        tone = "嫩绿" if (la_c < -2.0 and ll_c >= 30.0) else ("黄绿" if ll_c >= 25.0 else "尚匀")
        leaf_base_desc = f"{tone}({leaf_ratio_pct:.0f}%)"
    else:
        leaf_base_desc = "沉底/待人工"

    valid_px = int(np.count_nonzero(valid_mask))
    valid_ratio = round(valid_px / max(1, total_roi_px), 3)

    # 如果屏蔽条件过严导致像素过少，放宽为去除极暗与极亮
    if valid_px < max(50, int(total_roi_px * 0.12)):
        valid_mask = (circle_mask > 0) & (l_ch < 248) & (l_ch > 60)
        valid_px = int(np.count_nonzero(valid_mask))
        valid_ratio = round(valid_px / max(1, total_roi_px), 3)

    pixels = lab_img[valid_mask]
    if pixels.size == 0:
        return TeaSoupFeatures(quality_valid=False, valid_roi_ratio=0.0, color_shift_desc="有效汤面不足，需人工复核")

    l_cie, a_cie, b_cie = _cv_lab_to_cie_lab(
        float(np.median(pixels[:, 0])),
        float(np.median(pixels[:, 1])),
        float(np.median(pixels[:, 2])),
    )
    l_cie, a_cie, b_cie = round(l_cie, 2), round(a_cie, 2), round(b_cie, 2)

    delta_e: Optional[float] = None
    shift_desc = "基准参照样"
    if reference_soup is not None and reference_soup.quality_valid:
        dl = l_cie - reference_soup.lab_l
        da = a_cie - reference_soup.lab_a
        db = b_cie - reference_soup.lab_b
        delta_e = round(math.sqrt(dl * dl + da * da + db * db), 2)
        parts = []
        if abs(dl) >= 1.0:
            parts.append("偏深" if dl < 0 else "偏亮")
        if abs(da) >= 1.0:
            parts.append("偏绿" if da < 0 else "偏红")
        if abs(db) >= 1.0:
            parts.append("偏黄" if db > 0 else "偏淡")
        shift_desc = "、".join(parts) if parts else "与参照样接近"

    annotated = image_bgr.copy()
    cv2.circle(annotated, (cx, cy), soup_radius, (0, 210, 255), 2)
    de_text = f"dE={delta_e:.2f}" if delta_e is not None else "REF"
    cv2.putText(
        annotated,
        f"Lab({l_cie:.1f}, {a_cie:.1f}, {b_cie:.1f}) | {de_text}",
        (14, h - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 120, 220),
        2,
        cv2.LINE_AA,
    )

    saved_path = ""
    if annotated_save_path is not None:
        annotated_save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(annotated_save_path), annotated)
        saved_path = str(annotated_save_path)

    return TeaSoupFeatures(
        lab_l=l_cie,
        lab_a=a_cie,
        lab_b=b_cie,
        delta_e=delta_e,
        color_shift_desc=shift_desc,
        valid_roi_ratio=valid_ratio,
        leaf_ratio_pct=leaf_ratio_pct,
        leaf_base_desc=leaf_base_desc,
        quality_valid=valid_ratio >= 0.15,
        annotated_image_path=saved_path,
    )
