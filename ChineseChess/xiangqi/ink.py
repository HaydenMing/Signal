"""Typography, palette, and small hand-drawn interface symbols."""

import os
from pathlib import Path

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import QWidget

INK = "#f1e7d6"
MUTED = "#b4a18b"
GOLD = "#e4b57c"


def font(size: int, family: str = "Microsoft YaHei UI", *, bold=False, tracking=0) -> QFont:
    result = QFont(family)
    result.setPixelSize(size)
    result.setWeight(QFont.DemiBold if bold else QFont.Normal)
    if tracking:
        result.setLetterSpacing(QFont.AbsoluteSpacing, tracking)
    return result


def script_family() -> str:
    paths = [os.environ.get("XIANGQI_SCRIPT_FONT"),
             str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "STXINGKA.TTF")]
    for path in paths:
        if path and Path(path).is_file():
            identifier = QFontDatabase.addApplicationFont(path)
            if identifier >= 0:
                return QFontDatabase.applicationFontFamilies(identifier)[0]
    families = QFontDatabase().families()
    return next((name for name in ("STXingkai", "华文行楷", "KaiTi", "Microsoft YaHei UI") if name in families),
                QFont().defaultFamily())


def glyph_path(glyph: str, family: str, size: int) -> QPainterPath:
    path = QPainterPath()
    path.addText(QPointF(), font(size, family), glyph)
    center = path.boundingRect().center()
    return path.translated(-center.x(), -center.y())


def line(painter: QPainter, x: float, y: float, x2: float, y2: float) -> None:
    painter.drawLine(QPointF(x, y), QPointF(x2, y2))


def paint_symbol(painter: QPainter, name: str, color: str, width: float = 1.55) -> None:
    painter.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.setBrush(Qt.NoBrush)
    if name == "undo":
        path = QPainterPath(QPointF(4.5, 10))
        path.lineTo(13, 10)
        path.cubicTo(21, 10, 21, 19, 14, 19)
        path.lineTo(10, 19)
        painter.drawPath(path)
        line(painter, 4.5, 10, 9, 5.5)
        line(painter, 4.5, 10, 9, 14.5)
    elif name == "flip":
        line(painter, 8, 19, 8, 5)
        line(painter, 8, 5, 4.5, 8.5)
        line(painter, 8, 5, 11.5, 8.5)
        line(painter, 16, 5, 16, 19)
        line(painter, 16, 19, 12.5, 15.5)
        line(painter, 16, 19, 19.5, 15.5)
    elif name == "plus":
        line(painter, 6, 12, 18, 12)
        line(painter, 12, 6, 12, 18)
    elif name == "rules":
        painter.drawEllipse(QRectF(4, 4, 16, 16))
        path = QPainterPath(QPointF(9.7, 9.5))
        path.cubicTo(9.7, 6.8, 14.6, 6.8, 14.6, 9.3)
        path.cubicTo(14.6, 11, 12, 11, 12, 13.1)
        painter.drawPath(path)
        painter.drawPoint(QPointF(12, 16))
    elif name == "record":
        painter.drawRoundedRect(QRectF(6, 3.5, 13, 17), 2, 2)
        line(painter, 5, 8.5, 8, 8.5)
        line(painter, 5, 15.5, 8, 15.5)
        line(painter, 11, 9, 15.5, 9)
        line(painter, 11, 13, 15.5, 13)


def icon(name: str, color: str = GOLD) -> QIcon:
    pixmap = QPixmap(48, 48)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.Antialiasing)
        paint_symbol(painter, name, color)
    return QIcon(pixmap)


class Seal(QWidget):
    def __init__(self, family: str, glyph: str, size: int, background="#923b31", foreground="#ffedce"):
        super().__init__()
        self.setFixedSize(size, size)
        self.glyph = glyph_path(glyph, family, round(size * 0.56))
        self.background, self.foreground = background, foreground

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            size = self.width()
            painter.setPen(QPen(QColor(self.foreground), 0.7))
            painter.setBrush(QColor(self.background))
            painter.drawRoundedRect(QRectF(0.75, 0.75, size - 1.5, size - 1.5), 10, 10)
            painter.setBrush(Qt.NoBrush)
            painter.setOpacity(0.53)
            painter.drawRoundedRect(QRectF(4.5, 4.5, size - 9, size - 9), 7, 7)
            painter.setOpacity(1)
            painter.translate(size / 2, size / 2)
            painter.fillPath(self.glyph, QColor(self.foreground))
