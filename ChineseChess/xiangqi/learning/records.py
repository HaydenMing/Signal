"""Streaming JSONL examples shared by teacher annotation and self-play."""

from contextlib import contextmanager
import json
from pathlib import Path
from typing import Sequence

from xiangqi.game import Move
from .encoding import RULESET, SearchState, action_index


def example(state: SearchState, legal: Sequence[Move], choices: Sequence[Move], weights: Sequence[float],
            value: float | None) -> dict:
    turn = state.position.turn
    return {"rules": RULESET, "position": state.position.to_payload(), "repeats": state.repetitions,
            "legal": [action_index(move, turn) for move in legal],
            "policy": [[action_index(move, turn), weight] for move, weight in zip(choices, weights, strict=True)
                       if weight > 0], "value": value}


@contextmanager
def write_examples(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"数据分片已经存在：{path}")
    partial = path.with_name(path.name + ".partial")
    with partial.open("x", encoding="utf-8", newline="\n") as output:
        def append(row: dict):
            output.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        yield append
    partial.replace(path)
