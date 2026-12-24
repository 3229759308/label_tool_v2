"""Shortcuts and usage help dialog (F1)."""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout, QWidget


class HelpDialog(QDialog):
    def __init__(self, tier: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"Armor Labeler v2 ({tier.upper()}) 快捷键帮助")
        self.resize(560, 480)

        browser = QTextBrowser()
        browser.setHtml(
            """
            <h3>常用快捷键</h3>
            <ul>
              <li><b>Ctrl+O</b>：打开图片目录</li>
              <li><b>Ctrl+S</b>：立即保存当前标注（编辑后 900ms 亦自动保存）</li>
              <li><b>A / D</b>：上一张 / 下一张图片</li>
              <li><b>Enter</b>：将当前图片标记为已复核、保存并自动跳到下一张未复核图片</li>
              <li><b>N</b>：按当前预设新建目标（四点角点 / 两点画框 / 拖拽画框）</li>
              <li><b>右键 / Esc</b>：角点新建撤回上一点 / 取消当前新建</li>
              <li><b>1 ~ 9（及 0）</b>：快速切换选中目标（或新建默认）的类别</li>
              <li><b>B / R / G / C</b>：切换颜色（蓝 / 红 / 暗或白 / 循环切换）</li>
              <li><b>Tab</b>：循环切换当前图片的选中目标</li>
              <li><b>O</b>：将选中四角点一键自动重排为标准 LT→LB→RB→RT 顺序</li>
              <li><b>L / 按住 Shift / Ctrl+滚轮 / 按住 Alt</b>：开关自适应放大镜与十字准星（默认 10×，至少为画布 3×） / 按住 Shift 降速为放大镜内 1:1 精细瞄准 / Ctrl+滚轮调倍率（4×~32×） / 按住 Alt 查看原图亮度</li>
              <li><b>F</b>：图像自适应画布</li>
              <li><b>[ / ] / Ctrl+0</b>：降低 / 提高离线曝光（步进 0.5 EV，默认开启高光保护）/ 归零（仅影响画布显示）</li>
              <li><b>滚轮 / 中键或空格+左键拖动</b>：缩放 / 平移画布</li>
              <li><b>方向键 / Shift+方向键</b>：微调选中角点或目标（1 px / 10 px）</li>
              <li><b>Ctrl+Z / Ctrl+Shift+Z</b>：撤销 / 重做</li>
              <li><b>Delete</b>：删除选中目标</li>
              <li><b>I</b>：单张自动预标注（仅 Full 档）</li>
              <li><b>F1</b>：打开本帮助窗口</li>
            </ul>
            """
        )
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.addWidget(browser)
        layout.addWidget(buttons)
