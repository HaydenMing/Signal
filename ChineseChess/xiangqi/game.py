"""UI-independent Xiangqi state, rules, and match API."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cache
from threading import RLock
from typing import Iterable, Protocol

Square = tuple[int, int]
FILES = 9
RANKS = 10
PIECE_TYPES = "RHEAKCP"
LABELS = {"red": "车马相仕帅炮兵", "black": "车马象士将炮卒"}


class Side(str, Enum):
    RED = "red"
    BLACK = "black"

    @property
    def opponent(self) -> Side:
        return Side.BLACK if self is Side.RED else Side.RED


@dataclass(frozen=True)
class Piece:
    side: Side
    kind: str

    @property
    def glyph(self) -> str:
        return LABELS[self.side.value][PIECE_TYPES.index(self.kind)]

    @property
    def code(self) -> str:
        return self.kind if self.side is Side.RED else self.kind.lower()


def _square(value: object) -> Square:
    if isinstance(value, (tuple, list)) and len(value) == 2:
        row, col = value
        if type(row) is int and type(col) is int and 0 <= row < RANKS and 0 <= col < FILES:
            return row, col
    raise ValueError("棋盘坐标必须是范围内的整数 (row, col)")


@dataclass(frozen=True)
class Move:
    source: Square
    target: Square

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", _square(self.source))
        object.__setattr__(self, "target", _square(self.target))

    def to_payload(self) -> dict:
        return {"source": list(self.source), "target": list(self.target)}

    @classmethod
    def from_payload(cls, payload: dict) -> Move:
        return cls(_square(payload.get("source")), _square(payload.get("target")))

    @property
    def iccs(self) -> str:
        return "".join(f"{'abcdefghi'[col]}{9 - row}" for row, col in (self.source, self.target))


@dataclass(frozen=True)
class Position:
    board: tuple[tuple[Piece | None, ...], ...]
    turn: Side = Side.RED

    @classmethod
    def initial(cls) -> Position:
        return cls.from_rows((
            "rheakaehr", ".........", ".c.....c.", "p.p.p.p.p", ".........",
            ".........", "P.P.P.P.P", ".C.....C.", ".........", "RHEAKAEHR",
        ))

    @classmethod
    def from_rows(cls, rows: Iterable[str], turn: Side = Side.RED) -> Position:
        rows = tuple(rows)
        if len(rows) != RANKS or any(not isinstance(row, str) or len(row) != FILES for row in rows):
            raise ValueError("棋盘必须有十行，每行九格")
        allowed = set(PIECE_TYPES + PIECE_TYPES.lower() + ".")
        if any(set(row) - allowed for row in rows):
            raise ValueError("棋盘含有未知棋子编码")
        if any(sum(row.count(king) for row in rows) != 1 for king in "Kk"):
            raise ValueError("棋盘必须各有一枚帅、将")
        return cls(tuple(tuple(
            None if code == "." else Piece(Side.RED if code.isupper() else Side.BLACK, code.upper())
            for code in row
        ) for row in rows), Side(turn))

    @classmethod
    def from_payload(cls, payload: dict) -> Position:
        return cls.from_rows(payload["board"], Side(payload["turn"]))

    def to_payload(self) -> dict:
        return {
            "board": ["".join(piece.code if piece else "." for piece in row) for row in self.board],
            "turn": self.turn.value,
        }

    def at(self, square: Square) -> Piece | None:
        row, col = square
        return self.board[row][col]

    def pieces(self, side: Side | None = None) -> Iterable[tuple[Square, Piece]]:
        for row, cells in enumerate(self.board):
            for col, piece in enumerate(cells):
                if piece is not None and (side is None or piece.side is side):
                    yield (row, col), piece

    def general(self, side: Side) -> Square:
        return next(square for square, piece in self.pieces(side) if piece.kind == "K")


@dataclass(frozen=True)
class Status:
    in_check: bool = False
    reason: str | None = None
    winner: Side | None = None

    @property
    def finished(self) -> bool:
        return self.reason is not None


def _between(position: Position, source: Square, target: Square) -> int:
    row, col = source
    end_row, end_col = target
    if row == end_row:
        return sum(position.board[row][i] is not None for i in range(min(col, end_col) + 1, max(col, end_col)))
    return sum(position.board[i][col] is not None for i in range(min(row, end_row) + 1, max(row, end_row)))


def _own_bank(side: Side, row: int) -> bool:
    return row >= 5 if side is Side.RED else row <= 4


def _palace(side: Side, row: int, col: int) -> bool:
    return 3 <= col <= 5 and (row >= 7 if side is Side.RED else row <= 2)


def _reaches(position: Position, source: Square, target: Square, piece: Piece) -> bool:
    row, col = source
    end_row, end_col = target
    dr, dc = end_row - row, end_col - col
    distance = abs(dr), abs(dc)
    if distance == (0, 0):
        return False
    straight = dr == 0 or dc == 0
    side = piece.side
    kind = piece.kind

    if kind == "R":
        return straight and _between(position, source, target) == 0
    if kind == "C":
        return straight and _between(position, source, target) == int(position.at(target) is not None)
    if kind == "H":
        if distance == (2, 1):
            return position.at((row + dr // 2, col)) is None
        if distance == (1, 2):
            return position.at((row, col + dc // 2)) is None
        return False
    if kind == "E":
        return (distance == (2, 2) and _own_bank(side, end_row)
                and position.at((row + dr // 2, col + dc // 2)) is None)
    if kind == "A":
        return distance == (1, 1) and _palace(side, end_row, end_col)
    if kind == "P":
        forward = -1 if side is Side.RED else 1
        return (dr == forward and dc == 0) or (distance == (0, 1) and not _own_bank(side, row))

    occupant = position.at(target)
    if dc == 0 and occupant == Piece(side.opponent, "K"):
        return _between(position, source, target) == 0
    return sum(distance) == 1 and _palace(side, end_row, end_col)


@cache
def _candidate_squares(source: Square, kind: str) -> tuple[Square, ...]:
    row, col = source
    if kind in "RC":
        return tuple(sorted([(r, col) for r in range(RANKS) if r != row] +
                            [(row, c) for c in range(FILES) if c != col]))
    if kind == "H":
        offsets = tuple((r, c) for r in (-2, -1, 1, 2) for c in (-2, -1, 1, 2) if abs(r) + abs(c) == 3)
    elif kind in "EA":
        step = 2 if kind == "E" else 1
        offsets = ((-step, -step), (-step, step), (step, -step), (step, step))
    else:
        offsets = ((-1, 0), (0, -1), (0, 1), (1, 0))
    return tuple((row + dr, col + dc) for dr, dc in offsets
                 if 0 <= row + dr < RANKS and 0 <= col + dc < FILES)


class Rules:
    """Default casual-play rules. Override status to add repetition adjudication."""

    def in_check(self, position: Position, side: Side) -> bool:
        target = position.general(side)
        return any(_reaches(position, source, target, piece) for source, piece in position.pieces(side.opponent))

    def apply(self, position: Position, move: Move) -> Position:
        """Apply a previously validated move without mutating its position."""
        board = list(position.board)
        src_row, src_col = move.source
        dst_row, dst_col = move.target
        source = list(board[src_row])
        target = source if src_row == dst_row else list(board[dst_row])
        target[dst_col], source[src_col] = source[src_col], None
        board[src_row], board[dst_row] = tuple(source), tuple(target)
        return Position(tuple(board), position.turn.opponent)

    def _moves(self, position: Position, source: Square | None) -> Iterable[Move]:
        for start, piece in position.pieces(position.turn):
            if source is not None and source != start:
                continue
            for target in _candidate_squares(start, piece.kind):
                occupant = position.at(target)
                if occupant and (occupant.side is piece.side or occupant.kind == "K"):
                    continue
                if _reaches(position, start, target, piece):
                    move = Move(start, target)
                    if not self.in_check(self.apply(position, move), piece.side):
                        yield move

    def legal_moves(self, position: Position, source: Square | None = None) -> tuple[Move, ...]:
        return tuple(self._moves(position, source))

    def status(self, position: Position, previous: tuple[Position, ...] = ()) -> Status:
        checked = self.in_check(position, position.turn)
        if self.legal_moves(position):
            return Status(in_check=checked)
        return Status(checked, "checkmate" if checked else "stalemate", position.turn.opponent)


def _notation(position: Position, move: Move, piece: Piece) -> str:
    row, col = move.source
    end_row, end_col = move.target
    red = piece.side is Side.RED

    def number(value: int) -> str:
        return "一二三四五六七八九"[value - 1] if red else str(value)

    def file_number(file: int) -> str:
        return number(FILES - file if red else file + 1)

    same_file = sorted(square for square, other in position.pieces(piece.side)
                       if other.kind == piece.kind and square[1] == col)
    prefix = piece.glyph + file_number(col)
    if len(same_file) > 1:
        labels = {2: "前后", 3: "前中后", 4: "前二三后", 5: "前二三四后"}
        if len(same_file) not in labels:
            return move.iccs
        if piece.kind == "P" and any(
            sum(other == piece for other in (line[file] for line in position.board)) > 1
            for file in range(FILES) if file != col
        ):
            return move.iccs
        order = same_file if red else list(reversed(same_file))
        index = order.index(move.source)
        prefix = labels[len(same_file)][index] + piece.glyph
    if end_row == row:
        return prefix + "平" + file_number(end_col)
    advance = end_row < row if red else end_row > row
    end = file_number(end_col) if piece.kind in "HEA" else number(abs(end_row - row))
    return prefix + ("进" if advance else "退") + end


@dataclass(frozen=True)
class MoveRecord:
    move: Move
    piece: Piece
    captured: Piece | None
    before: Position
    notation: str
    status: Status


@dataclass(frozen=True)
class Snapshot:
    position: Position
    status: Status
    history: tuple[MoveRecord, ...]
    revision: int


@dataclass(frozen=True)
class MoveRequest:
    snapshot: Snapshot
    legal_moves: tuple[Move, ...]


class Agent(Protocol):
    """Synchronous engine/model contract. Run slow implementations in a worker."""

    def choose_move(self, request: MoveRequest) -> Move | None: ...


class IllegalMove(ValueError):
    pass


class StalePosition(ValueError):
    pass


class Game:
    """Thread-safe owner of the live match and its monotonic revision."""

    def __init__(self, rules: Rules | None = None, position: Position | None = None) -> None:
        self.rules = rules if rules is not None else Rules()
        self._initial = position if position is not None else Position.initial()
        self._lock = RLock()
        self._snapshot = Snapshot(self._initial, self.rules.status(self._initial), (), 0)

    @property
    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    def request_move(self, source: Square | None = None) -> MoveRequest:
        with self._lock:
            snapshot = self._snapshot
            moves = () if snapshot.status.finished else self.rules.legal_moves(snapshot.position, source)
            return MoveRequest(snapshot, moves)

    def submit(self, move: Move, *, expected_revision: int | None = None) -> MoveRecord:
        with self._lock:
            snapshot = self._snapshot
            if expected_revision is not None and expected_revision != snapshot.revision:
                raise StalePosition("局面版本已变化")
            if snapshot.status.finished:
                raise IllegalMove("本局已结束")
            before = snapshot.position
            piece = before.at(move.source)
            if piece is None or move not in self.rules.legal_moves(before, move.source):
                raise IllegalMove("这一步不符合当前行棋规则")
            after = self.rules.apply(before, move)
            previous = tuple(record.before for record in snapshot.history) + (before,)
            status = self.rules.status(after, previous)
            record = MoveRecord(move, piece, before.at(move.target), before, _notation(before, move, piece), status)
            self._snapshot = Snapshot(after, status, snapshot.history + (record,), snapshot.revision + 1)
            return record

    def undo(self) -> MoveRecord | None:
        with self._lock:
            snapshot = self._snapshot
            if not snapshot.history:
                return None
            record = snapshot.history[-1]
            history = snapshot.history[:-1]
            status = history[-1].status if history else self.rules.status(record.before)
            self._snapshot = Snapshot(record.before, status, history, snapshot.revision + 1)
            return record

    def reset(self, position: Position | None = None) -> Snapshot:
        with self._lock:
            initial = position if position is not None else self._initial
            status = self.rules.status(initial)
            self._initial = initial
            self._snapshot = Snapshot(initial, status, (), self._snapshot.revision + 1)
            return self._snapshot
