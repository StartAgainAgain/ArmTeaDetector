#!/usr/bin/env python3
"""珠茶智能辅助审评机器人系统快捷启动脚本。"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tea_review_robot.main import run_app

if __name__ == "__main__":
    sys.exit(run_app())
