"""Shared move, state, and rules conventions for training and inference."""

from dataclasses import dataclass
from itertools import groupby
import re

from xiangqi.game import Move, Position, Rules, Side, Snapshot, Square, Status

ACTION_COUNT = 90 * 90
INPUT_PLANES = 15
RULESET = "casual-threefold-v1"
KINDS = "RHEAKCP"


def oriented(square: Square, turn: Side) -> Square:
    row, col = square
    return (row, col) if turn is Side.RED else (9 - row, 8 - col)


def action_index(move: Move, turn: Side) -> int:
    (r1, c1), (r2, c2) = oriented(move.source, turn), oriented(move.target, turn)
    return (r1 * 9 + c1) * 90 + r2 * 9 + c2


def move_from_iccs(text: str) -> Move:
    if not re.fullmatch(r"[a-i][0-9][a-i][0-9]", text):
        raise ValueError(f"无效的 ICCS 走法 {text!r}")
    return Move((9 - int(text[1]), ord(text[0]) - ord("a")),
                (9 - int(text[3]), ord(text[2]) - ord("a")))


def position_fen(position: Position) -> str:
    names = str.maketrans("HEhe", "NBnb")
    rows = ["".join(str(len(list(group))) if code == "." else "".join(group).translate(names)
                    for code, group in groupby(row)) for row in position.to_payload()["board"]]
    side = "w" if position.turn is Side.RED else "b"
    return f"{'/'.join(rows)} {side} - - 0 1"


@dataclass(frozen=True)
class SearchState:
    position: Position
    previous: tuple[Position, ...] = ()

    @classmethod
    def from_snapshot(cls, snapshot: Snapshot) -> "SearchState":
        return cls(snapshot.position, tuple(record.before for record in snapshot.history))

    def after(self, move: Move, rules: Rules) -> "SearchState":
        return SearchState(rules.apply(self.position, move), self.previous + (self.position,))

    @property
    def repetitions(self) -> int:
        # The latest previous position is the opponent's turn.
        return sum(previous == self.position for previous in self.previous[-2::-2])


class LearningRules(Rules):
    """Shared rules for model matches. Third occurrence is a draw."""

    def inspect(self, state: SearchState) -> tuple[tuple[Move, ...], Status]:
        position = state.position
        moves = self.legal_moves(position)
        if moves and state.repetitions < 2:
            return moves, Status()
        return (), self._terminal(position, bool(moves))

    def _terminal(self, position: Position, has_moves: bool) -> Status:
        checked = self.in_check(position, position.turn)
        if has_moves:
            return Status(checked, "repetition_draw")
        return Status(checked, "checkmate" if checked else "stalemate", position.turn.opponent)

    def status(self, position: Position, previous: tuple[Position, ...] = ()) -> Status:
        moves, status = self.inspect(SearchState(position, previous))
        return Status(in_check=self.in_check(position, position.turn)) if moves else status
