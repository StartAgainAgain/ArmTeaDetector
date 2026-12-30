"""独立可选的人工评审弹窗对话框（点击对照表「待评审 / 已评审」弹出，支持查看、修改与保存）。"""

from __future__ import annotations

from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from tea_review_robot.config.models import TeaSampleRecord


class ManualReviewDialog(QDialog):
    """查看/编辑单个茶样人工评审意见的弹窗。"""

    DISPOSITIONS = [
        "沿用AI建议",
        "人工确认通过",
        "复查整碎",
        "复查汤色",
        "需重泡复做",
        "不合格退回",
    ]

    def __init__(self, record: TeaSampleRecord, parent=None):
        super().__init__(parent)
        self.record = record
        self.cleared = False

        status_txt = "已评审（可查看/修改）" if record.manual_reviewed else "待评审"
        self.setWindowTitle(f"人工感官评审 — {record.sample_id}（{record.label}）[{status_txt}]")
        self.resize(500, 360)
        self.setStyleSheet(
            """
            QDialog {
                background-color: #f8fafc;
                color: #0f172a;
                font-family: "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
                font-size: 13px;
            }
            QLineEdit, QComboBox, QTextEdit {
                background-color: #ffffff;
                color: #0f172a;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 6px 8px;
            }
            QPushButton {
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 600;
                color: #ffffff;
                background-color: #2563eb;
            }
            QPushButton#btnSave { background-color: #059669; }
            QPushButton#btnSave:hover { background-color: #047857; }
            QPushButton#btnClear { background-color: #d97706; }
            QPushButton#btnClear:hover { background-color: #b45309; }
            QPushButton#btnCancel { background-color: #64748b; }
            QPushButton#btnCancel:hover { background-color: #475569; }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        hdr = QLabel(f"茶样：{record.sample_id}（{record.label}） · 第 {record.round_no} 轮 · {status_txt}")
        hdr.setStyleSheet("font-size:15px; font-weight:700; color:#065f46;")
        root.addWidget(hdr)

        form = QFormLayout()
        form.setSpacing(10)

        self.edt_aroma = QLineEdit(record.manual_aroma)
        self.edt_aroma.setPlaceholderText("如：清香高爽 / 栗香 / 尚纯（可选）")

        self.edt_taste = QLineEdit(record.manual_taste)
        self.edt_taste.setPlaceholderText("如：醇厚鲜爽 / 尚浓 / 略涩（可选）")

        self.cmb_disp = QComboBox()
        self.cmb_disp.addItems(self.DISPOSITIONS)
        cur_disp = record.manual_disposition or "沿用AI建议"
        idx = self.cmb_disp.findText(cur_disp)
        self.cmb_disp.setCurrentIndex(idx if idx >= 0 else 0)

        self.txt_comment = QTextEdit()
        self.txt_comment.setPlainText(record.manual_comment)
        self.txt_comment.setPlaceholderText("输入评茶员对干茶外形、汤色、叶底及内质的复核意见与改判理由...")
        self.txt_comment.setMinimumHeight(110)

        form.addRow("香气评语:", self.edt_aroma)
        form.addRow("滋味评语:", self.edt_taste)
        form.addRow("复核判定:", self.cmb_disp)
        form.addRow("评审意见:", self.txt_comment)
        root.addLayout(form, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        if record.manual_reviewed:
            btn_clear = QPushButton("清除为待评审")
            btn_clear.setObjectName("btnClear")
            btn_clear.clicked.connect(self._on_clear)
            btn_row.addWidget(btn_clear)
        btn_row.addStretch()

        btn_cancel = QPushButton("关闭")
        btn_cancel.setObjectName("btnCancel")
        btn_cancel.clicked.connect(self.reject)

        btn_save = QPushButton("保存评审")
        btn_save.setObjectName("btnSave")
        btn_save.clicked.connect(self.accept)

        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save)
        root.addLayout(btn_row)

    def _on_clear(self) -> None:
        self.cleared = True
        self.accept()

    def get_values(self) -> tuple[str, str, str, str]:
        return (
            self.edt_aroma.text().strip(),
            self.edt_taste.text().strip(),
            self.cmb_disp.currentText(),
            self.txt_comment.toPlainText().strip(),
        )
