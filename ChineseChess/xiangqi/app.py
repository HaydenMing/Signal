"""PyQt desktop shell for local and neural Xiangqi matches."""

import argparse
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

from PyQt5.QtCore import QRectF, QSize, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QColor, QKeySequence, QLinearGradient, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QLayout, QMainWindow, QPushButton,
    QScrollArea, QShortcut, QStackedWidget, QVBoxLayout, QWidget,
)

from .board import BoardView
from .game import Game, IllegalMove, Move, Side, StalePosition
from .inference import background
from .model_process import ProcessAgent
from .ink import GOLD, INK, MUTED, Seal, font, icon, line, script_family

STYLE = """
QMainWindow, QWidget#root { background: #1a1715; }
QLabel { background: transparent; }
QFrame#header { background: #211c19; border-bottom: 1px solid #3b3029; }
QFrame#card { background: #251f1b; border: 1px solid #42362e; border-radius: 15px; }
QFrame#rule { background: #3d322a; border: 0; }
QFrame#scoreRed { background: #34241f; border: 1px solid #58382e; border-radius: 8px; }
QFrame#scoreBlack { background: #292522; border: 1px solid #473c33; border-radius: 8px; }
QFrame#recordRow { background: #2c241e; border: 0; border-radius: 6px; }
QFrame#recordRowAlt { background: #251f1b; border: 0; }
QWidget#recordBody, QScrollArea { background: #251f1b; border: 0; }
QScrollBar:vertical { background: #251f1b; width: 7px; margin: 1px; }
QScrollBar::handle:vertical { background: #604b3d; border-radius: 2px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QPushButton {
    background: #29231f; color: #efe2cf; border: 1px solid #514237;
    border-radius: 8px; padding: 0px 13px;
}
QPushButton:hover { background: #382c24; border-color: #8a654c; }
QPushButton:pressed { background: #221b17; }
QPushButton:focus { border-color: #e2af75; }
QPushButton:disabled { background: #241f1c; border-color: #3a302a; color: #7f7165; }
QPushButton#primary { background: #a54135; border-color: #bb5747; color: #fff1dd; }
QPushButton#primary:hover { background: #b74d3f; border-color: #d07258; }
QPushButton#primary:pressed { background: #8b362d; }
QPushButton#primary:focus { border-color: #f1c38c; }
QDialog#dialog { background: #251f1b; }
QComboBox { background: #29231f; color: #efe2cf; border: 1px solid #514237;
    border-radius: 7px; padding: 6px 10px; min-width: 90px; }
QComboBox QAbstractItemView { background: #29231f; color: #efe2cf; selection-background-color: #704435; }
QToolTip { color: #f3e5d2; background: #32271f; border: 1px solid #765541; padding: 6px; }
"""


def label(text, size=14, color=INK, *, family="Microsoft YaHei UI", bold=False, tracking=0):
    widget = QLabel(text)
    widget.setFont(font(size, family, bold=bold, tracking=tracking))
    widget.setStyleSheet(f"color: {color};")
    return widget


def button(text, symbol=None, *, primary=False, height=41):
    widget = QPushButton(text)
    widget.setFont(font(14, bold=True))
    widget.setCursor(Qt.PointingHandCursor)
    widget.setFixedHeight(height)
    if primary:
        widget.setObjectName("primary")
    if symbol:
        widget.setIcon(icon(symbol, "#ffe8cb" if primary else GOLD))
        widget.setIconSize(QSize(19, 19))
    return widget


def card():
    frame = QFrame()
    frame.setObjectName("card")
    return frame


def rule():
    frame = QFrame()
    frame.setObjectName("rule")
    frame.setFixedHeight(1)
    return frame


class PlayingSurface(QWidget):
    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            rect = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
            tint = QLinearGradient(rect.topLeft(), rect.bottomRight())
            tint.setColorAt(0, QColor("#2a211c"))
            tint.setColorAt(.48, QColor("#211b17"))
            tint.setColorAt(1, QColor("#211b17"))
            painter.setPen(QPen(QColor("#43352d"), 1))
            painter.setBrush(tint)
            painter.drawRoundedRect(rect, 17, 17)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor("#352a24"), 1))
            painter.drawRoundedRect(rect.adjusted(7, 7, -7, -7), 12, 12)
            painter.setPen(QPen(QColor("#634a37"), 1))
            for x, y, dx, dy in ((20, 20, 1, 1), (rect.right() - 20, 20, -1, 1),
                                (20, rect.bottom() - 20, 1, -1), (rect.right() - 20, rect.bottom() - 20, -1, -1)):
                line(painter, x, y, x + 13 * dx, y)
                line(painter, x, y, x, y + 13 * dy)


class GameWindow(QMainWindow):
    snapshot_changed = pyqtSignal(object)

    def __init__(self, game: Game | None = None, *, human_sides: Iterable[Side] = (Side.RED, Side.BLACK),
                 mode_name: str = "本地双人", allow_local_match_controls: bool = True,
                 submit_move: Callable[[Move, int], None] | None = None, enable_model_picker: bool = False,
                 model_simulations: int = 64, model_device: str = "cpu", model_mode: str = "human-red"):
        super().__init__()
        self.game = game if game is not None else Game()
        self.human_sides = frozenset(Side(side) for side in human_sides)
        self.allow_local_match_controls = allow_local_match_controls
        self._model_picker_enabled = (enable_model_picker and allow_local_match_controls
                                      and self.human_sides == frozenset(Side) and submit_move is None)
        self._local_game = self.game
        self._local_mode_name = mode_name
        self._model_simulations = model_simulations
        self._model_device = model_device
        self._requested_mode = model_mode
        self._match_mode = "local"
        self._model_path = None
        self._ai_paused = False
        self._model_loading = False
        self._loading_agent = None
        self._closing = False
        self._agent = None
        self._pending_ai = None
        self._model_error = ""
        self.script = script_family()
        self._history_revision = -1
        self.setWindowTitle("楚河汉界 · 中国象棋")
        self.setWindowIcon(icon("record"))
        self.setMinimumSize(990, 655)
        self.resize(1320, 852)
        self.setStyleSheet(STYLE)

        root = QWidget(objectName="root")
        shell = QVBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        shell.addWidget(self._header(mode_name))

        main = QHBoxLayout()
        main.setContentsMargins(38, 23, 38, 25)
        main.setSpacing(24)
        main.addLayout(self._playing_area(submit_move), 1)

        sidebar = QWidget()
        sidebar.setFixedWidth(334)
        rail = QVBoxLayout(sidebar)
        rail.setContentsMargins(0, 0, 0, 0)
        rail.setSpacing(14)
        rail.addWidget(self._turn_card())
        rail.addWidget(self._history_card(), 1)
        rail.addWidget(self._controls())
        main.addWidget(sidebar)
        shell.addLayout(main, 1)
        self.setCentralWidget(root)

        self.board.changed.connect(self.refresh)
        self._shortcuts = []
        shortcuts = [("F", self._flip), ("F1", self._show_rules)]
        if allow_local_match_controls:
            shortcuts += [("Ctrl+Z", self._undo), ("Ctrl+N", self._new_game)]
        for key, action in shortcuts:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(action)
            self._shortcuts.append(shortcut)
        self.refresh()

    def _header(self, mode_name):
        header = QFrame(objectName="header")
        header.setFixedHeight(76)
        row = QHBoxLayout(header)
        row.setContentsMargins(38, 0, 38, 0)
        row.setSpacing(13)
        row.addWidget(Seal(self.script, "弈", 43))
        wordmark = QVBoxLayout()
        wordmark.setAlignment(Qt.AlignVCenter)
        wordmark.setSpacing(0)
        wordmark.addWidget(label("楚河汉界", 24, family="Noto Serif SC", bold=True, tracking=2))
        wordmark.addWidget(label("XIANGQI", 10, GOLD, family="Segoe UI", bold=True, tracking=3))
        row.addLayout(wordmark)
        row.addStretch(1)
        self.mode_label = label(f"●   {mode_name}", 12, "#d9b591", bold=True)
        self.mode_label.setTextFormat(Qt.PlainText)
        self.mode_label.setAlignment(Qt.AlignCenter)
        self.mode_label.setMinimumWidth(109)
        self.mode_label.setFixedHeight(32)
        self.mode_label.setStyleSheet("color: #d9b591; background: #30251f; border: 1px solid #52392d; border-radius: 16px; padding: 0 12px;")
        row.addWidget(self.mode_label)
        if self._model_picker_enabled:
            self.mode_label.hide()
            self.mode_combo = QComboBox()
            self.mode_combo.setAccessibleName("对弈模式")
            for text, mode in (("本地双人", "local"), ("人机 · 人执红", "human-red"),
                               ("人机 · 人执黑", "human-black"), ("机机对战", "selfplay")):
                self.mode_combo.addItem(text, mode)
            self.mode_combo.currentIndexChanged.connect(self._mode_changed)
            row.addWidget(self.mode_combo)
            self.device_combo = QComboBox()
            self.device_combo.setAccessibleName("推理设备")
            for text, device in (("CPU", "cpu"), ("GPU · DirectML", "directml"), ("GPU · CUDA", "cuda")):
                self.device_combo.addItem(text, device)
            self.device_combo.setCurrentIndex(self.device_combo.findData(self._model_device))
            self.device_combo.currentIndexChanged.connect(self._device_changed)
            row.addWidget(self.device_combo)
            self.model_button = button("加载模型…", height=34)
            self.model_button.clicked.connect(self._pick_model)
            row.addWidget(self.model_button)
        help_button = button("规则", "rules", height=34)
        help_button.setToolTip("行棋规则 · F1")
        help_button.clicked.connect(self._show_rules)
        row.addWidget(help_button)
        return header

    def _playing_area(self, submit_move):
        area = QVBoxLayout()
        area.setSpacing(10)
        heading = QHBoxLayout()
        heading.addWidget(label("对弈", 28, family="Noto Serif SC", bold=True, tracking=2))
        heading.addStretch()
        self.orientation = label("", 12, MUTED)
        heading.addWidget(self.orientation)
        area.addLayout(heading)

        surface = PlayingSurface()
        body = QVBoxLayout(surface)
        body.setContentsMargins(0, 0, 0, 0)
        self.board = BoardView(self.game, self.script, self.human_sides, submit_move)
        body.addWidget(self.board)
        area.addWidget(surface, 1)

        footer = QHBoxLayout()
        self.hint = label("", 12, MUTED)
        self.hint.setMinimumHeight(22)
        footer.addWidget(self.hint)
        footer.addStretch()
        self.backend_label = label("", 11, GOLD)
        footer.addWidget(self.backend_label)
        footer.addWidget(label("方向键定位  ·  回车确认", 11, "#a49381"))
        area.addLayout(footer)
        return area

    def _turn_card(self):
        frame = card()
        column = QVBoxLayout(frame)
        column.setContentsMargins(17, 15, 17, 16)
        column.setSpacing(11)
        header = QHBoxLayout()
        header.addWidget(label("当前对局", 14, MUTED, bold=True, tracking=1))
        header.addStretch()
        self.state_badge = label("", 11, GOLD)
        header.addWidget(self.state_badge)
        column.addLayout(header)

        self.turn_title = label("", 27, family="Noto Serif SC", bold=True, tracking=1)
        column.addWidget(self.turn_title)
        scores = QHBoxLayout()
        scores.setSpacing(8)
        self.totals = {}
        for side, text, glyph, background in ((Side.RED, "红方", "帅", "#933b31"),
                                              (Side.BLACK, "黑方", "将", "#443c34")):
            badge = QFrame(objectName="scoreRed" if side is Side.RED else "scoreBlack")
            content = QHBoxLayout(badge)
            content.setContentsMargins(8, 6, 8, 6)
            content.setSpacing(6)
            content.addWidget(Seal(self.script, glyph, 25, background, "#ecd3ae"))
            content.addWidget(label(text, 12, "#efddc7"))
            content.addStretch()
            self.totals[side] = label("", 11, MUTED)
            content.addWidget(self.totals[side])
            scores.addWidget(badge, 1)
        column.addLayout(scores)
        return frame

    def _history_card(self):
        frame = card()
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 14, 16, 13)
        layout.setSpacing(9)
        bar = QHBoxLayout()
        symbol = QLabel()
        symbol.setPixmap(icon("record").pixmap(19, 19))
        bar.addWidget(symbol)
        bar.addWidget(label("行棋记录", 16, bold=True))
        bar.addStretch()
        self.count = label("", 11, MUTED)
        self.count.setStyleSheet("color: #c7ac91; background: #312820; border-radius: 6px; padding: 3px 7px;")
        bar.addWidget(self.count)
        layout.addLayout(bar)
        layout.addWidget(rule())

        labels = QHBoxLayout()
        labels.setContentsMargins(8, 0, 8, 0)
        index = label("回合", 11, MUTED)
        index.setFixedWidth(41)
        labels.addWidget(index)
        labels.addWidget(label("红方", 11, "#e69a82"), 1)
        labels.addWidget(label("黑方", 11, "#cbbdae"), 1)
        layout.addLayout(labels)

        self.records = QStackedWidget()
        empty = QWidget()
        centered = QVBoxLayout(empty)
        centered.setAlignment(Qt.AlignCenter)
        centered.setSpacing(12)
        mark = QLabel()
        mark.setFixedSize(52, 52)
        mark.setAlignment(Qt.AlignCenter)
        mark.setStyleSheet("background: #2e251f; border-radius: 26px; border: 1px solid #4a392e;")
        mark.setPixmap(icon("record", "#b28c6a").pixmap(26, 26))
        centered.addWidget(mark, 0, Qt.AlignHCenter)
        centered.addWidget(label("暂无行棋记录", 12, MUTED), 0, Qt.AlignHCenter)
        self.records.addWidget(empty)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setAccessibleName("行棋记录")
        self.scroll.verticalScrollBar().rangeChanged.connect(self._scroll_to_latest)
        moves = QWidget(objectName="recordBody")
        self.move_rows = QVBoxLayout(moves)
        self.move_rows.setContentsMargins(0, 0, 5, 0)
        self.move_rows.setSpacing(3)
        self.move_rows.setSizeConstraint(QLayout.SetMinAndMaxSize)
        self.move_rows.setAlignment(Qt.AlignTop)
        self.scroll.setWidget(moves)
        self.records.addWidget(self.scroll)
        layout.addWidget(self.records, 1)
        return frame

    def _controls(self):
        actions = QWidget()
        layout = QVBoxLayout(actions)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.undo_button = button("悔棋", "undo")
        self.undo_button.setToolTip("撤回上一步 · Ctrl+Z")
        self.undo_button.clicked.connect(self._undo)
        self.undo_button.setVisible(self.allow_local_match_controls)
        row.addWidget(self.undo_button)
        self.flip_button = button("翻转棋盘", "flip")
        self.flip_button.setToolTip("切换棋盘方向 · F")
        self.flip_button.clicked.connect(self._flip)
        row.addWidget(self.flip_button)
        layout.addLayout(row)
        self.pause_button = button("暂停对战")
        self.pause_button.clicked.connect(self._toggle_pause)
        self.pause_button.setVisible(False)
        layout.addWidget(self.pause_button)
        self.new_button = button("新开一局", "plus", primary=True, height=45)
        self.new_button.setToolTip("重新开局 · Ctrl+N")
        self.new_button.clicked.connect(self._new_game)
        self.new_button.setVisible(self.allow_local_match_controls)
        layout.addWidget(self.new_button)
        return actions

    def _show_history(self, history):
        while self.move_rows.count():
            self.move_rows.takeAt(0).widget().deleteLater()
        current = {}
        rounds = []
        for record in history:
            if record.piece.side in current:
                rounds.append(current)
                current = {}
            current[record.piece.side] = record
            if record.piece.side is Side.BLACK:
                rounds.append(current)
                current = {}
        if current:
            rounds.append(current)
        for index, moves in enumerate(rounds, 1):
            row = QFrame(objectName="recordRow" if index % 2 else "recordRowAlt")
            row.setMinimumHeight(32)
            columns = QHBoxLayout(row)
            columns.setContentsMargins(8, 2, 4, 2)
            number = label(f"{index:02d}", 12, MUTED, family="Segoe UI")
            number.setFixedWidth(41)
            columns.addWidget(number)
            for side in Side:
                record = moves.get(side)
                recent = record is history[-1]
                color = "#f2bd87" if recent else "#dcccba"
                cell = label(record.notation if record else "—", 13, color if record else "#74665a", bold=recent)
                if record:
                    cell.setToolTip(record.move.iccs)
                columns.addWidget(cell, 1)
            self.move_rows.addWidget(row)
        self.records.setCurrentIndex(1 if history else 0)
        if history:
            self.move_rows.activate()
            self._scroll_to_latest()

    def _scroll_to_latest(self):
        scrollbar = self.scroll.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _pick_model(self):
        if self._model_loading:
            return
        folder = self._model_path.parent if self._model_path else Path(__file__).resolve().parent.parent / "models"
        path, _ = QFileDialog.getOpenFileName(self, "加载象棋模型", str(folder), "模型权重 (*.safetensors)")
        if path and self._can_switch_mode():
            self.load_model(Path(path))
        else:
            self._sync_mode_combo()

    def _sync_mode_combo(self):
        self.mode_combo.blockSignals(True)
        self.mode_combo.setCurrentIndex(self.mode_combo.findData(self._match_mode))
        self.mode_combo.blockSignals(False)

    def _mode_changed(self):
        mode = self.mode_combo.currentData()
        if self._model_loading or not self._can_switch_mode():
            self._sync_mode_combo()
            return
        self._requested_mode = mode
        if mode == "local":
            self._local_game.reset()
            self._switch_mode(None, self._local_game)
        elif self._agent is not None:
            from .learning.encoding import LearningRules
            self._switch_mode(self._agent, Game(rules=LearningRules()))
        elif self._model_path is not None:
            self.load_model(self._model_path)
        else:
            self._pick_model()

    def _device_changed(self):
        device = self.device_combo.currentData()
        if self._agent is not None:
            if not self._can_switch_mode():
                self.device_combo.blockSignals(True)
                self.device_combo.setCurrentIndex(self.device_combo.findData(self._model_device))
                self.device_combo.blockSignals(False)
                return
            self.load_model(self._model_path, device=device)
        else:
            self._model_device = device

    def _toggle_pause(self):
        self._ai_paused = not self._ai_paused
        self.refresh()

    def _can_switch_mode(self):
        return not self.game.snapshot.history or self._dialog(
            "切换对弈模式", "切换模式将开始一盘新棋。", "切换", True)

    def load_model(self, path: Path, *, device: str | None = None):
        """Load and verify weights in a worker before starting the selected match."""
        if not self._model_picker_enabled or self._model_loading:
            return
        self._model_loading = True
        self._model_error = ""
        self._loading_path = Path(path)
        self._loading_device = device or self._model_device
        self._loading_agent = ProcessAgent(path, self._model_simulations, self._loading_device)
        self.board.setEnabled(False)
        self.model_button.setEnabled(False)
        self.mode_combo.setEnabled(False)
        self.device_combo.setEnabled(False)
        self.refresh()
        background(self._loading_agent.load, self._model_loaded)

    @pyqtSlot(object, str)
    def _model_loaded(self, agent, error):
        if self._closing:
            if agent is not None:
                agent.close()
            return
        self._loading_agent = None
        self._model_loading = False
        self.board.setEnabled(True)
        self.model_button.setEnabled(True)
        self.mode_combo.setEnabled(True)
        self.device_combo.setEnabled(True)
        if error:
            self._model_error = error
            self._sync_mode_combo()
            self.device_combo.blockSignals(True)
            self.device_combo.setCurrentIndex(self.device_combo.findData(self._model_device))
            self.device_combo.blockSignals(False)
            self.refresh()
            return
        self._model_path = self._loading_path
        self._model_device = self._loading_device
        if self._requested_mode == "local":
            self._requested_mode = "human-red"
        from .learning.encoding import LearningRules
        self._switch_mode(agent, Game(rules=LearningRules()))

    def _switch_mode(self, agent, game):
        if self._agent is not None and self._agent is not agent:
            self._agent.close()
        self._agent, self.game = agent, game
        self._model_error = ""
        self._ai_paused = False
        self._match_mode = self._requested_mode if agent is not None else "local"
        sides = {"human-red": (Side.RED,), "human-black": (Side.BLACK,), "selfplay": (), "local": tuple(Side)}
        self.human_sides = frozenset(sides[self._match_mode])
        self.board.game = game
        self.board.human_sides = self.human_sides
        self.board.selected, self.board.targets = None, ()
        self._history_revision = -1
        title = "机机对战" if self._match_mode == "selfplay" else "人机对弈" if agent is not None else self._local_mode_name
        self.mode_label.setText(f"●   {title}")
        self._sync_mode_combo()
        if self._match_mode == "human-black":
            self.board.flipped = True
        elif self._match_mode == "human-red":
            self.board.flipped = False
        self.backend_label.setText(f"epoch {agent.epoch} · {agent.device_name}" if agent is not None else "")
        self.model_button.setToolTip(str(self._model_path) if self._model_path else "")
        self.refresh()

    def _schedule_ai(self):
        if (self._agent is None or self._pending_ai is not None or self._model_error
                or self._model_loading or self._ai_paused or self._closing):
            return
        game = self.game
        snapshot = game.snapshot
        if snapshot.status.finished or snapshot.position.turn in self.human_sides:
            return
        request = game.request_move()
        if request.snapshot.revision != snapshot.revision or not request.legal_moves:
            return
        self._pending_ai = game, request.snapshot.revision
        background(partial(self._agent.choose_move, request), self._ai_finished)

    @pyqtSlot(object, str)
    def _ai_finished(self, move, error):
        if self._closing or self._pending_ai is None:
            return
        game, revision = self._pending_ai
        self._pending_ai = None
        if game is self.game and game.snapshot.revision == revision and not self._ai_paused:
            if not error and move is not None:
                try:
                    game.submit(move, expected_revision=revision)
                except StalePosition:
                    pass
                except IllegalMove as problem:
                    error = str(problem)
            elif not error:
                error = "当前回合未收到模型走法"
            self._model_error = error
        self.refresh()

    def refresh(self):
        """Update the window after a game mutation. Call on the Qt GUI thread."""
        snapshot = self.game.snapshot
        self.board.synchronize(snapshot)
        self.orientation.setText("黑方在下" if self.board.flipped else "红方在下")
        turn = "红方" if snapshot.position.turn is Side.RED else "黑方"
        status = snapshot.status
        if status.finished:
            title = {Side.RED: "红方获胜", Side.BLACK: "黑方获胜", None: "和棋"}[status.winner]
            badge = "已结束"
            hint = {"checkmate": "将死", "stalemate": "困毙", "repetition_draw": "同一局面第三次出现，判和"}.get(status.reason, "本局结束")
        else:
            title = f"{turn}行棋"
            badge = "被将军" if status.in_check else "进行中"
            if snapshot.position.turn not in self.human_sides:
                hint = "象棋模型正在思考…" if self._agent is not None else f"等待{turn}落子。"
            elif self.board.selected is not None:
                hint = f"已选{snapshot.position.at(self.board.selected).glyph} · {len(self.board.targets)} 个合法落点"
            elif status.in_check:
                hint = "本方被将军，请选择可以解将的走法。"
            else:
                hint = "选择己方棋子，点击标记的交叉点落子。"
        accent = "#f3ad98" if status.in_check else "#e6bf89"
        self.turn_title.setText(title)
        self.state_badge.setText(badge)
        self.state_badge.setStyleSheet(
            f"color: {accent}; background: #392b22; border: 1px solid #593f31; border-radius: 8px; padding: 4px 8px;"
        )
        if self._model_loading:
            hint = "正在加载象棋模型…"
        elif self._model_error:
            hint = "模型处理失败。将鼠标移到这里查看原因。"
        elif self._ai_paused:
            hint = "对战已暂停，点击继续对战恢复。"
        self.hint.setText(hint)
        self.hint.setToolTip(self._model_error)
        for side in Side:
            remaining = sum(1 for _ in snapshot.position.pieces(side))
            self.totals[side].setText(f"{remaining} 子")
        self.undo_button.setEnabled(self.allow_local_match_controls and bool(snapshot.history) and not self._model_loading)
        self.new_button.setEnabled(not self._model_loading)
        self.pause_button.setVisible(self._agent is not None)
        self.pause_button.setEnabled(not self._model_loading and not status.finished)
        self.pause_button.setText("继续对战" if self._ai_paused else "暂停对战")
        if snapshot.revision != self._history_revision:
            self._history_revision = snapshot.revision
            self.count.setText(f"{len(snapshot.history)} 步")
            self._show_history(snapshot.history)
            self.snapshot_changed.emit(snapshot)
        self._schedule_ai()

    def _undo(self):
        if self.allow_local_match_controls and not self._model_loading:
            history = self.game.snapshot.history
            if self._match_mode in ("human-red", "human-black") and history and history[-1].piece.side not in self.human_sides:
                self.game.undo()
            if self._match_mode == "selfplay":
                self._ai_paused = True
            self.game.undo()
            self._model_error = ""
            self.refresh()

    def _flip(self):
        self.board.flip()
        self.refresh()

    def _dialog(self, title, message, action, cancel=False):
        dialog = QDialog(self, objectName="dialog")
        dialog.setWindowTitle(title)
        dialog.setMinimumWidth(425)
        body = QVBoxLayout(dialog)
        body.setContentsMargins(22, 20, 22, 20)
        body.setSpacing(16)
        body.addWidget(label(title, 23, family="Noto Serif SC", bold=True))
        text = label(message, 14, "#dac8b3")
        text.setWordWrap(True)
        text.setTextFormat(Qt.PlainText)
        body.addWidget(text)
        controls = QHBoxLayout()
        controls.addStretch()
        if cancel:
            close = button("取消")
            close.clicked.connect(dialog.reject)
            controls.addWidget(close)
            close.setFocus()
        confirm = button(action, primary=True)
        confirm.clicked.connect(dialog.accept)
        confirm.setAutoDefault(False)
        controls.addWidget(confirm)
        body.addLayout(controls)
        return dialog.exec_() == QDialog.Accepted

    def _new_game(self):
        if not self.allow_local_match_controls or self._model_loading:
            return
        if self.game.snapshot.history and not self._dialog("新开一局", "开始新对局将清空当前棋谱。", "重新开局", True):
            return
        self.game.reset()
        self._ai_paused = False
        self._model_error = ""
        self.refresh()

    def _show_rules(self):
        repetition = ("人机模式第三次出现同一盘面且行棋方相同时判和。"
                      if self._agent is not None else "当前使用休闲规则，长将、长捉及循环局面由双方自行处理。")
        self._dialog("行棋规则", "红方先走，双方轮流移动一枚棋子。\n\n"
                     "车走直线，马走日字且不能蹩腿，炮隔一子吃棋。象走田字且不能过河或塞象眼。"
                     "士斜走一步，将帅直走一步，两者都限于九宫。兵卒过河前只能前进，过河后也可以横走一步。\n\n"
                     "将帅不得在同一列无子相隔。轮到一方且无合法走法时，该方告负。"
                     + repetition, "知道了")

    def closeEvent(self, event):
        self._closing = True
        if self._loading_agent is not None:
            self._loading_agent.close()
        if self._agent is not None:
            self._agent.close()
        super().closeEvent(event)


def main() -> int:
    parser = argparse.ArgumentParser(description="楚河汉界 · 中国象棋")
    parser.add_argument("--model", type=Path, help="启动时加载训练导出的 checkpoint")
    parser.add_argument("--simulations", type=int, default=64, help="模型每步搜索次数")
    parser.add_argument("--device", choices=("cpu", "directml", "cuda"), default="cpu", help="本地模型推理设备")
    parser.add_argument("--mode", choices=("human-red", "human-black", "selfplay"), default="human-red", help="加载模型后的对战模式")
    args = parser.parse_args()
    if args.simulations < 0:
        parser.error("--simulations 不能小于 0")
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication([])
    app.setApplicationName("楚河汉界")
    window = GameWindow(enable_model_picker=True, model_simulations=args.simulations,
                        model_device=args.device, model_mode=args.mode)
    available = app.primaryScreen().availableGeometry()
    window.resize(min(1320, available.width() - 45), min(852, available.height() - 54))
    window.move(available.center() - window.rect().center())
    window.show()
    model_path = args.model or Path(__file__).resolve().parent.parent / "models" / "best.safetensors"
    if args.model is not None or model_path.is_file():
        window.load_model(model_path)
    return app.exec_()
