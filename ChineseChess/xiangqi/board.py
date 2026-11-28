"""The painted board and its mouse/keyboard input."""

from collections.abc import Callable
import random

from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient
from PyQt5.QtWidgets import QWidget

from .game import Game, IllegalMove, Move, Side, Snapshot, Square, StalePosition
from .ink import font, glyph_path, line

WIDTH, HEIGHT = 552, 612
ORIGIN_X, ORIGIN_Y, STEP = 56, 58.5, 55
GRID_INK = "#705134"


def _box(x: float, y: float, radius: float) -> QRectF:
    return QRectF(x - radius, y - radius, radius * 2, radius * 2)


def _lacquered_wood() -> QPixmap:
    surface = QPixmap(WIDTH * 2, HEIGHT * 2)
    surface.setDevicePixelRatio(2)
    surface.fill(Qt.transparent)
    rng = random.Random(17)
    with QPainter(surface) as painter:
        painter.setRenderHint(QPainter.Antialiasing)
        panel = QPainterPath()
        panel.addRoundedRect(QRectF(0.7, 0.7, WIDTH - 1.4, HEIGHT - 1.4), 15, 15)
        varnish = QLinearGradient(30, 0, WIDTH, HEIGHT)
        for stop, color in ((0, "#d8a66b"), (0.23, "#ebc28a"), (0.54, "#e4b67e"),
                            (0.77, "#d7a36d"), (1, "#e2b982")):
            varnish.setColorAt(stop, QColor(color))
        painter.fillPath(panel, varnish)
        painter.save()
        painter.setClipPath(panel)
        for _ in range(880):
            y = rng.uniform(-6, HEIGHT + 6)
            x = rng.uniform(-180, WIDTH)
            length = rng.uniform(12, 740)
            sway = rng.uniform(-3, 5)
            path = QPainterPath(QPointF(x, y))
            path.cubicTo(x + length * .25, y - sway, x + length * .65, y + sway, x + length, y - sway / 2)
            tint = QColor(96, 56, 29, rng.randint(3, 24)) if rng.random() < .72 else QColor(255, 232, 188, rng.randint(4, 36))
            painter.setPen(QPen(tint, rng.uniform(.2, 1.3)))
            painter.drawPath(path)
        painter.restore()
        painter.setPen(QPen(QColor("#99663e"), 1.4))
        painter.drawPath(panel)
        painter.setPen(QPen(QColor(255, 234, 187, 163), 0.8))
        painter.drawRoundedRect(QRectF(4, 4, WIDTH - 8, HEIGHT - 8), 12, 12)
        painter.setPen(QPen(QColor(107, 61, 30, 153), 0.7))
        painter.drawRoundedRect(QRectF(9, 9, WIDTH - 18, HEIGHT - 18), 8, 8)
        painter.setPen(QPen(QColor(131, 79, 42, 120), 0.55))
        painter.drawRoundedRect(QRectF(12, 12, WIDTH - 24, HEIGHT - 24), 6, 6)
    return surface


def _paint_grid(painter: QPainter) -> None:
    left, top = ORIGIN_X, ORIGIN_Y
    right, bottom = left + 8 * STEP, top + 9 * STEP
    painter.setPen(QPen(QColor(GRID_INK), .95))
    for row in range(10):
        y = top + row * STEP
        line(painter, left, y, right, y)
    for col in range(1, 8):
        x = left + col * STEP
        line(painter, x, top, x, top + 4 * STEP)
        line(painter, x, top + 5 * STEP, x, bottom)
    painter.drawRect(QRectF(left, top, right - left, bottom - top))
    for row in (0, 7):
        y = top + row * STEP
        a, b = left + 3 * STEP, left + 5 * STEP
        line(painter, a, y, b, y + 2 * STEP)
        line(painter, b, y, a, y + 2 * STEP)

    for row, columns in ((2, (1, 7)), (3, (0, 2, 4, 6, 8)), (6, (0, 2, 4, 6, 8)), (7, (1, 7))):
        for col in columns:
            x, y = left + col * STEP, top + row * STEP
            for dx in (-1, 1):
                if 0 <= col + dx <= 8:
                    for dy in (-1, 1):
                        line(painter, x + 4.5 * dx, y + 4.5 * dy, x + 10 * dx, y + 4.5 * dy)
                        line(painter, x + 4.5 * dx, y + 4.5 * dy, x + 4.5 * dx, y + 10 * dy)


class BoardView(QWidget):
    changed = pyqtSignal()

    def __init__(self, game: Game, script: str, human_sides: frozenset[Side],
                 submit_move: Callable[[Move, int], None] | None = None):
        super().__init__()
        self.game = game
        self.human_sides = human_sides
        self.submit_move = submit_move
        self.snapshot = game.snapshot
        self.selected: Square | None = None
        self.targets: tuple[Square, ...] = ()
        self.flipped = False
        self.cursor = (6, 4)
        self.show_cursor = False
        self.hover = None
        self.wood = _lacquered_wood()
        self.glyphs = {glyph: glyph_path(glyph, script, 35) for glyph in "车马相仕帅炮兵象士将卒"}
        self.river = tuple(glyph_path(word, script, 35) for word in ("楚 河", "汉 界"))
        self.setMinimumSize(420, 424)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("象棋棋盘")
        self.setAccessibleDescription("用方向键选择交叉点，按回车选子或落子。")

    def sizeHint(self):
        return QSize(688, 620)

    def synchronize(self, snapshot: Snapshot):
        if snapshot.revision != self.snapshot.revision:
            self.selected = None
            self.targets = ()
        self.snapshot = snapshot
        self.update()

    def flip(self):
        self.flipped = not self.flipped
        self.hover = None
        self.update()

    def _layout(self) -> tuple[float, float, float]:
        scale = min((self.width() - 32) / WIDTH, (self.height() - 22) / HEIGHT)
        return (self.width() - WIDTH * scale) / 2, (self.height() - HEIGHT * scale) / 2, scale

    def _display_square(self, square: Square) -> Square:
        row, col = square
        return (9 - row, 8 - col) if self.flipped else square

    def _anchor(self, square: Square) -> QPointF:
        row, col = self._display_square(square)
        return QPointF(ORIGIN_X + col * STEP, ORIGIN_Y + row * STEP)

    def point_for(self, square: Square) -> QPointF:
        """Return the on-screen widget coordinate of a model square."""
        x, y, scale = self._layout()
        point = self._anchor(square)
        return QPointF(x + point.x() * scale, y + point.y() * scale)

    def _square_at(self, point: QPointF) -> Square | None:
        x, y, scale = self._layout()
        col = ((point.x() - x) / scale - ORIGIN_X) / STEP
        row = ((point.y() - y) / scale - ORIGIN_Y) / STEP
        nearest = round(row), round(col)
        if (0 <= nearest[0] < 10 and 0 <= nearest[1] < 9
                and (row - nearest[0]) ** 2 + (col - nearest[1]) ** 2 < .47 ** 2):
            return self._display_square(nearest)
        return None

    def _click(self, square: Square | None):
        self.synchronize(self.game.snapshot)
        if square is None or not self.can_play:
            return
        piece = self.snapshot.position.at(square)
        if self.selected is not None and square in self.targets:
            move = Move(self.selected, square)
            self.selected, self.targets = None, ()
            try:
                if self.submit_move is None:
                    self.game.submit(move, expected_revision=self.snapshot.revision)
                else:
                    self.submit_move(move, self.snapshot.revision)
            except (IllegalMove, StalePosition):
                pass
            self.synchronize(self.game.snapshot)
        elif square == self.selected:
            self.selected, self.targets = None, ()
        elif piece is not None and piece.side is self.snapshot.position.turn:
            request = self.game.request_move(square)
            if request.snapshot.revision == self.snapshot.revision:
                self.selected = square
                self.targets = tuple(move.target for move in request.legal_moves)
            else:
                self.synchronize(request.snapshot)
        self.changed.emit()
        self.update()

    @property
    def can_play(self) -> bool:
        return not self.snapshot.status.finished and self.snapshot.position.turn in self.human_sides

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            square = self._square_at(event.localPos())
            if square is not None:
                self.cursor = square
            self.show_cursor = False
            self._click(square)

    def mouseMoveEvent(self, event):
        square = self._square_at(event.localPos())
        if self.hover != square:
            self.hover = square
            piece = self.snapshot.position.at(square) if square is not None else None
            interactive = self.can_play and (
                square in self.targets or (piece is not None and piece.side is self.snapshot.position.turn)
            )
            self.setCursor(Qt.PointingHandCursor if interactive else Qt.ArrowCursor)
            self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def focusInEvent(self, event):
        self.show_cursor = event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason)
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self.show_cursor = False
        self.update()
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        arrows = {Qt.Key_Left: (0, -1), Qt.Key_Right: (0, 1), Qt.Key_Up: (-1, 0), Qt.Key_Down: (1, 0)}
        if event.key() in arrows:
            dr, dc = arrows[event.key()]
            row, col = self._display_square(self.cursor)
            self.cursor = self._display_square((min(9, max(0, row + dr)), min(8, max(0, col + dc))))
            self.show_cursor = True
            self.update()
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.show_cursor = True
            self._click(self.cursor)
        elif event.key() == Qt.Key_Escape:
            self.selected, self.targets = None, ()
            self.changed.emit()
            self.update()
        else:
            super().keyPressEvent(event)

    def _paint_river(self, painter: QPainter) -> None:
        mid_y = ORIGIN_Y + 4.5 * STEP
        for x, text in zip((WIDTH / 2 - 111, WIDTH / 2 + 111), self.river):
            painter.fillPath(text.translated(x, mid_y), QColor("#68452d"))

        painter.setPen(QPen(QColor(114, 71, 39, 119), .8))
        painter.setBrush(Qt.NoBrush)
        for y, span in ((mid_y - 4, 18), (mid_y + 1, 23), (mid_y + 6, 13)):
            ripple = QPainterPath(QPointF(WIDTH / 2 - span, y))
            ripple.cubicTo(WIDTH / 2 - span / 3, y - 4, WIDTH / 2 + span / 3, y + 4, WIDTH / 2 + span, y)
            painter.drawPath(ripple)

    def _paint_coordinates(self, painter: QPainter) -> None:
        painter.setFont(font(11, "Microsoft YaHei UI"))
        painter.setPen(QColor("#634329"))
        for col in range(9):
            x = ORIGIN_X + col * STEP
            top = "一二三四五六七八九"[col] if self.flipped else str(col + 1)
            bottom = str(9 - col) if self.flipped else "九八七六五四三二一"[col]
            painter.drawText(QRectF(x - 15, 17, 30, 15), Qt.AlignCenter, top)
            painter.drawText(QRectF(x - 15, HEIGHT - 32, 30, 15), Qt.AlignCenter, bottom)

    def _paint_piece(self, painter: QPainter, point: QPointF, side: Side, glyph: str, active: bool) -> None:
        red = side is Side.RED
        edge = QColor("#8f3928" if red else "#4d3a2a")
        ink = QColor("#9b2c23" if red else "#33281f")
        x, y = point.x(), point.y()
        radius = 21.8
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(68, 36, 20, 53))
        painter.drawEllipse(_box(x + .7, y + 2.8, radius + 1.2))
        painter.setPen(QPen(edge, 1.25))
        painter.setBrush(QColor("#b47c50" if red else "#9e7553"))
        painter.drawEllipse(_box(x, y + 1.55, radius))
        face = QRadialGradient(QPointF(x - 4, y - 7), 32)
        face.setColorAt(0, QColor("#ffedca" if red else "#f8e6c4"))
        face.setColorAt(.68, QColor("#f3d5a5" if red else "#ecd0a4"))
        face.setColorAt(1, QColor("#deb279" if red else "#cba37a"))
        painter.setBrush(face)
        painter.drawEllipse(_box(x, y - .6, radius))
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(255, 246, 215, 185), .8))
        painter.drawEllipse(_box(x, y - .6, radius - 1.7))
        ring = QColor(edge)
        ring.setAlpha(208)
        painter.setPen(QPen(ring, .95))
        painter.drawEllipse(_box(x, y - .6, radius - 4.1))
        painter.fillPath(self.glyphs[glyph].translated(x, y - .7), ink)
        if active:
            painter.setPen(QPen(QColor("#fff2cb"), 1.8))
            painter.drawEllipse(_box(x, y, 25.1))
            painter.setPen(QPen(QColor("#9a422e"), 1.0))
            painter.drawEllipse(_box(x, y, 26.5))

    def _paint_marks(self, painter: QPainter) -> None:
        history = self.snapshot.history
        if history:
            for square in (history[-1].move.source, history[-1].move.target):
                point = self._anchor(square)
                painter.setBrush(QColor(139, 61, 34, 37))
                painter.setPen(QPen(QColor(139, 61, 34, 161), 1.2))
                painter.drawRoundedRect(_box(point.x(), point.y(), 25.2), 6, 6)
        for target in self.targets:
            point = self._anchor(target)
            if self.snapshot.position.at(target) is None:
                painter.setPen(QPen(QColor("#f8dda8"), 1.35))
                painter.setBrush(QColor("#9d412f"))
                painter.drawEllipse(_box(point.x(), point.y(), 5.0 if self.hover == target else 4.2))

    def paintEvent(self, event):
        x, y, scale = self._layout()
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.translate(x, y)
            painter.scale(scale, scale)
            painter.setPen(Qt.NoPen)
            for blur in range(9, 0, -1):
                painter.setBrush(QColor(12, 8, 6, 7 + (9 - blur) * 2))
                painter.drawRoundedRect(QRectF(-blur, 5 - blur, WIDTH + 2 * blur, HEIGHT + 2 * blur), 17, 17)
            painter.drawPixmap(0, 0, self.wood)
            _paint_grid(painter)
            self._paint_river(painter)
            self._paint_coordinates(painter)
            self._paint_marks(painter)
            position = self.snapshot.position
            checked = position.general(position.turn) if self.snapshot.status.in_check else None
            for square, piece in position.pieces():
                point = self._anchor(square)
                if square == checked:
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QColor(187, 34, 22, 134))
                    painter.drawEllipse(_box(point.x(), point.y(), 28))
                self._paint_piece(painter, point, piece.side, piece.glyph, square == self.selected)
                if square in self.targets:
                    painter.setBrush(Qt.NoBrush)
                    painter.setPen(QPen(QColor("#a23124"), 2.1))
                    painter.drawEllipse(_box(point.x(), point.y(), 25.6))
            if self.show_cursor and self.hasFocus():
                point = self._anchor(self.cursor)
                painter.setPen(QPen(QColor("#713322"), 1.5, Qt.DashLine))
                painter.setBrush(Qt.NoBrush)
                painter.drawRoundedRect(_box(point.x(), point.y(), 26.5), 6, 6)
