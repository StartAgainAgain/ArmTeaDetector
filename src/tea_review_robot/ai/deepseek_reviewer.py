"""基于本地视觉特征 + DeepSeek 文本 API 的珠茶智能辅助审评服务（含离线规则降级）。"""

from __future__ import annotations

from typing import List, Optional, Tuple
import requests

from tea_review_robot.config.models import AIReviewResult, TeaSampleRecord
from tea_review_robot.config.settings import AIConfig, RulesConfig


class DeepSeekReviewer:
    """将干茶/茶汤量化指标、过程计时与审评规则送入 DeepSeek 生成标准术语审评结论。"""

    def __init__(self, ai_cfg: AIConfig, rules_cfg: RulesConfig):
        self.ai_cfg = ai_cfg
        self.rules_cfg = rules_cfg

    def update_config(self, ai_cfg: AIConfig, rules_cfg: RulesConfig) -> None:
        self.ai_cfg = ai_cfg
        self.rules_cfg = rules_cfg

    def _local_rule_evaluate(
        self,
        record: TeaSampleRecord,
        ref_record: Optional[TeaSampleRecord],
    ) -> Tuple[str, List[str], str]:
        """根据配置阈值给出确定性的本地处置建议与异常标记。"""
        flags: List[str] = []

        if record.is_reference:
            summary = "本杯为本轮成交参照样（R），已建立外形碎片与汤色 Lab 基准。"
            return "参照基准", flags, summary

        # 1. 制样计时校验
        if record.steep_timeout_flag or (
            record.steep_actual_s > 0
            and abs(record.steep_actual_s - record.steep_target_s) > self.rules_cfg.steep_tolerance_s
        ):
            diff_s = record.steep_actual_s - record.steep_target_s
            flags.append(f"静泡时长偏差 {diff_s:+.1f}s（超出 ±{self.rules_cfg.steep_tolerance_s}s 容差）")

        # 2. 干茶碎片差值校验
        if record.dry_features and ref_record and ref_record.dry_features:
            frag_diff = record.dry_features.fragment_ratio_pct - ref_record.dry_features.fragment_ratio_pct
            if abs(frag_diff) > self.rules_cfg.fragment_diff_threshold_pct:
                flags.append(
                    f"干茶疑似碎片占比 {record.dry_features.fragment_ratio_pct:.2f}% "
                    f"（较参照样 {frag_diff:+.2f} 个百分点，超出 {self.rules_cfg.fragment_diff_threshold_pct:.1f}% 阈值）"
                )

        # 3. 汤色相对色差校验
        if record.soup_features and record.soup_features.delta_e is not None:
            if record.soup_features.delta_e > self.rules_cfg.delta_e_threshold:
                flags.append(
                    f"茶汤相对色差 ΔE*ab={record.soup_features.delta_e:.2f} "
                    f"（{record.soup_features.color_shift_desc}，超出 {self.rules_cfg.delta_e_threshold:.2f} 阈值）"
                )

        if any("静泡时长偏差" in f for f in flags):
            disposition = "计时超限，建议复做"
        elif any("碎片" in f for f in flags) and any("色差" in f for f in flags):
            disposition = "复查整碎与汤色"
        elif any("碎片" in f for f in flags):
            disposition = "复查整碎"
        elif any("色差" in f for f in flags):
            disposition = "复查汤色"
        else:
            disposition = "转人工审评"

        if flags:
            summary = f"处置建议：{disposition}。触发复核项：" + "；".join(flags) + "。"
        else:
            summary = "制样计时、干茶整碎与相对汤色均在对照阈值内，建议转入人工完整感官审评（核查香气、滋味与叶底）。"

        return disposition, flags, summary

    def _build_prompt(
        self,
        record: TeaSampleRecord,
        ref_record: Optional[TeaSampleRecord],
        disposition: str,
        flags: List[str],
    ) -> str:
        focus_str = "、".join(self.rules_cfg.focus_items)
        dry = record.dry_features
        soup = record.soup_features

        lines = [
            "你是一名熟悉 GB/T 23776-2018《茶叶感官审评方法》与 GB/T 14487-2017《茶叶感官审评术语》的精制珠茶辅助审评专家。",
            f"本次检测关注维度：{focus_str}。",
            f"规则说明：{self.rules_cfg.custom_rule_note}",
            "",
            f"【当前茶样信息】",
            f"- 茶样编号：{record.sample_id}（{record.label}），轮次：第 {record.round_no} 轮，是否参照样：{'是' if record.is_reference else '否'}",
            f"- 识码结果：{record.scanned_code or '未扫码/手动确认'}",
            f"- 制样计时：取水等待 {record.water_wait_actual_s:.1f}s（设定 {record.water_wait_target_s}s）；"
            f"静泡时长 {record.steep_actual_s:.1f}s（设定 {record.steep_target_s}s）",
        ]

        if dry:
            lines.append(
                f"- 干茶视觉特征：颗粒数 {dry.particle_count}，形状 {dry.shape_desc or dry.avg_roundness}，"
                f"色泽 {dry.color_desc or dry.mean_lab}，疑似碎片面积占比 {dry.fragment_ratio_pct:.2f}%，"
                f"净度 {dry.cleanliness_desc or f'{dry.cleanliness_pct:.0f}%'}"
            )
        if soup:
            de_str = f"{soup.delta_e:.2f}" if soup.delta_e is not None else "基准(无差值)"
            lines.append(
                f"- 茶汤与叶底视觉特征：CIE L*={soup.lab_l:.2f}, a*={soup.lab_a:.2f}, b*={soup.lab_b:.2f}，"
                f"相对色差 ΔE*ab={de_str}，偏色方向：{soup.color_shift_desc}，"
                f"叶底辅助观察：{soup.leaf_base_desc or '待人工'}"
            )

        if ref_record and not record.is_reference:
            lines.append("")
            lines.append("【同轮参照样 R 基准数据】")
            if ref_record.dry_features:
                lines.append(
                    f"- R 干茶：碎片占比 {ref_record.dry_features.fragment_ratio_pct:.2f}%，"
                    f"圆整度 {ref_record.dry_features.avg_roundness:.2f}"
                )
            if ref_record.soup_features:
                lines.append(
                    f"- R 茶汤：Lab({ref_record.soup_features.lab_l:.2f}, "
                    f"{ref_record.soup_features.lab_a:.2f}, {ref_record.soup_features.lab_b:.2f})"
                )

        lines.extend(
            [
                "",
                f"【系统规则初判】处置建议：{disposition}",
                f"触发提示：{'；'.join(flags) if flags else '无异常触发'}",
                "",
                "请输出简洁、专业、可直接在大屏展示的中文辅助审评报告（控制在 220 字以内），包含：",
                "1. 外形（形状、色泽、整碎、净度）辅助观察结论；",
                "2. 汤色与制样过程一致性评价；",
                "3. 面向评茶员的下一步复核建议（客观提醒香气、滋味、叶底需人工感官确认）。",
            ]
        )
        return "\n".join(lines)

    def review(
        self,
        record: TeaSampleRecord,
        ref_record: Optional[TeaSampleRecord] = None,
    ) -> AIReviewResult:
        disposition, flags, local_summary = self._local_rule_evaluate(record, ref_record)
        prompt = self._build_prompt(record, ref_record, disposition, flags)

        api_key = self.ai_cfg.api_key.strip()
        base_url = self.ai_cfg.api_base_url.strip().rstrip("/")
        if not api_key:
            return AIReviewResult(
                source="local_fallback",
                disposition=disposition,
                summary=local_summary,
                detailed_report=self._build_local_report(record, ref_record, disposition, flags, "未配置 DeepSeek API Key，已使用本地量化规则生成"),
                flags=flags,
            )

        try:
            url = f"{base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.ai_cfg.model or "deepseek-chat",
                "temperature": float(self.ai_cfg.temperature),
                "messages": [
                    {"role": "system", "content": "你是严谨的珠茶感官辅助审评助手，使用国标术语简明输出。"},
                    {"role": "user", "content": prompt},
                ],
            }
            resp = requests.post(url, json=payload, headers=headers, timeout=self.ai_cfg.timeout_seconds)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()
            return AIReviewResult(
                source="deepseek",
                disposition=disposition,
                summary=local_summary,
                detailed_report=content,
                flags=flags,
            )
        except Exception as exc:
            return AIReviewResult(
                source="local_fallback",
                disposition=disposition,
                summary=local_summary,
                detailed_report=self._build_local_report(record, ref_record, disposition, flags, f"DeepSeek 调用异常({exc})，已自动降级为本地审评报告"),
                flags=flags,
            )

    def _build_local_report(
        self,
        record: TeaSampleRecord,
        ref_record: Optional[TeaSampleRecord],
        disposition: str,
        flags: List[str],
        reason: str,
    ) -> str:
        dry = record.dry_features
        soup = record.soup_features
        lines = [f"【辅助审评结论：{disposition}】"]
        if dry:
            lines.append(
                f"1. 外形（整碎/圆整）：检出颗粒 {dry.particle_count} 粒，疑似碎片占比 {dry.fragment_ratio_pct:.2f}%，圆整度 {dry.avg_roundness:.2f}。"
            )
        if soup:
            de_str = f"ΔE*ab={soup.delta_e:.2f}（{soup.color_shift_desc}）" if soup.delta_e is not None else "参照基准"
            lines.append(
                f"2. 汤色与过程：Lab({soup.lab_l:.1f}, {soup.lab_a:.1f}, {soup.lab_b:.1f})，{de_str}；静泡用时 {record.steep_actual_s:.0f}s。"
            )
        if flags:
            lines.append("3. 复核提醒：" + "；".join(flags) + "。")
        else:
            lines.append("3. 复核提醒：视觉与过程数据未见异常，请评茶员结合实物复核香气、滋味与叶底。")
        lines.append(f"（注：{reason}）")
        return "\n".join(lines)
