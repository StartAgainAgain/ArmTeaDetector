"""独立可选的人工评审弹窗对话框（角色 A · 评茶员感官复核舱，深空琥珀金 HUD 风格）。"""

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
    """查看/编辑单个茶样人工评审意见的弹窗（角色 A 感官终审）。"""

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
        self.setWindowTitle(f"角色 A · 人工感官复核 — {record.sample_id}（{record.label}）[{status_txt}]")
        self.resize(520, 390)
        self.setStyleSheet(
            """
            QDialog {
                background-color: #050c19;
                color: #f1f5f9;
                font-family: "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
                font-size: 13px;
            }
            QLabel { color: #cbd5e1; background: transparent; }
            QLineEdit, QComboBox, QTextEdit {
                background-color: #091529;
                color: #f8fafc;
                border: 1px solid #26416b;
                border-radius: 6px;
                padding: 7px 9px;
            }
            QLineEdit:focus, QComboBox:focus, QTextEdit:focus {
                border: 1px solid #f59e0b;
            }
            QComboBox QAbstractItemView {
                background-color: #091529;
                color: #f8fafc;
                border: 1px solid #f59e0b;
                selection-background-color: #b45309;
            }
            QPushButton {
                border-radius: 7px;
                padding: 8px 16px;
                font-weight: 700;
                color: #ffffff;
                background-color: #162642;
                border: 1px solid #2b446e;
            }
            QPushButton#btnSave {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #00c896);
                color: #03150e;
                border: 1px solid #00f5a0;
                font-weight: 800;
            }
            QPushButton#btnSave:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #10b981, stop:1 #00f5a0);
            }
            QPushButton#btnClear {
                background-color: rgba(245, 158, 11, 45);
                color: #fbbf24;
                border: 1px solid #f59e0b;
            }
            QPushButton#btnClear:hover { background-color: #d97706; color: #ffffff; }
            QPushButton#btnCancel:hover { background-color: #21385e; border: 1px solid #38bdf8; }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        role_tag = QLabel("◈ 角色 A · 评茶规范与感官终审（香气 · 滋味 · 叶底人工把关）")
        role_tag.setStyleSheet(
            "background:rgba(245,158,11,30); color:#fbbf24; border:1px solid #f59e0b; "
            "border-radius:6px; padding:5px 10px; font-size:12px; font-weight:800;"
        )
        root.addWidget(role_tag)

        hdr = QLabel(f"茶样：{record.sample_id}（{record.label}） · 第 {record.round_no} 轮 · {status_txt}")
        hdr.setStyleSheet("font-size:15px; font-weight:800; color:#00f5a0;")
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

        btn_save = QPushButton("✓ 保存感官评审")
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
