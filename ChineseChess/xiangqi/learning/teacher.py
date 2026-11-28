"""Pikafish UCI process and root annotations."""

from dataclasses import dataclass
from math import exp, tanh
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
from time import monotonic
from typing import Sequence

from xiangqi.game import Move, Position
from .encoding import move_from_iccs, position_fen


@dataclass(frozen=True)
class Variation:
    move: Move
    cp: int | None = None
    mate: int | None = None


class UciTeacher:
    def __init__(self, command: Sequence[str], *, multipv: int = 4, threads: int = 1,
                 net: Path | None = None, timeout: float = 60.):
        self.multipv, self.timeout = multipv, timeout
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        self.lines: Queue = Queue()
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            self._send("uci")
            self._wait_for("uciok")
            self._send(f"setoption name Threads value {threads}")
            self._send(f"setoption name MultiPV value {multipv}")
            if net is not None:
                self._send(f"setoption name EvalFile value {net.resolve()}")
            self.new_game()
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                self.lines.put(line.strip())
        finally:
            self.lines.put(None)

    def _send(self, command: str):
        if "\n" in command or "\r" in command:
            raise ValueError("UCI 命令只能包含一行")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _receive(self, deadline: float) -> str:
        try:
            line = self.lines.get(timeout=max(0., deadline - monotonic()))
        except Empty as error:
            raise TimeoutError("皮卡鱼响应超时，请检查搜索预算和引擎配置") from error
        if monotonic() >= deadline:
            raise TimeoutError("皮卡鱼响应超时，请检查搜索预算和引擎配置")
        if line is None:
            raise RuntimeError("皮卡鱼已退出")
        if "critical error" in line.lower():
            raise RuntimeError(line)
        return line

    def _wait_for(self, token: str):
        deadline = monotonic() + self.timeout
        while self._receive(deadline) != token:
            pass

    def new_game(self):
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def analyse(self, initial: Position, moves: Sequence[Move], *, nodes: int) -> tuple[Variation, ...]:
        command = f"position fen {position_fen(initial)}"
        if moves:
            command += " moves " + " ".join(move.iccs for move in moves)
        self._send(command)
        self._send(f"go nodes {nodes}")
        deadline = monotonic() + self.timeout
        by_depth: dict[int, dict[int, Variation]] = {}
        while True:
            parts = self._receive(deadline).split()
            if not parts:
                continue
            if parts[0] == "bestmove":
                if parts[1] in ("(none)", "0000"):
                    return ()
                best = move_from_iccs(parts[1])
                break
            if (parts[0] != "info" or "string" in parts or not {"depth", "score", "pv"}.issubset(parts)
                    or "lowerbound" in parts or "upperbound" in parts):
                continue
            depth = int(parts[parts.index("depth") + 1])
            rank = int(parts[parts.index("multipv") + 1]) if "multipv" in parts else 1
            kind, value = parts[parts.index("score") + 1:parts.index("score") + 3]
            move = move_from_iccs(parts[parts.index("pv") + 1])
            if kind in ("cp", "mate"):
                by_depth.setdefault(depth, {})[rank] = Variation(move, **{kind: int(value)})
        depths = [depth for depth, variations in by_depth.items()
                  if 1 in variations and variations[1].move == best]
        if not depths:
            return (Variation(best),)
        # An abruptly stopped search can leave a higher depth with only one line.
        depth = max(depths, key=lambda item: (len(by_depth[item]), item))
        return tuple(variation for _, variation in sorted(by_depth[depth].items()))

    def close(self):
        try:
            if self.process.poll() is None:
                try:
                    self._send("quit")
                    self.process.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    self.process.kill()
                    self.process.wait()
        finally:
            self.reader.join()
            self.process.stdin.close()
            self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def teacher_targets(lines: Sequence[Variation], legal: Sequence[Move], *,
                    temperature: float) -> tuple[tuple[Move, ...], tuple[float, ...], float | None]:
    if not lines or lines[0].move not in legal:
        raise ValueError("皮卡鱼返回的首选走法与项目规则不一致")
    choices = {line.move: line for line in reversed(lines) if line.move in legal}
    variations = [choices[move] for move in dict.fromkeys(line.move for line in lines) if move in choices]

    def score(line: Variation) -> float:
        if line.mate is not None:
            return (20000 - abs(line.mate)) * (1 if line.mate > 0 else -1)
        return 0. if line.cp is None else max(-10000., min(10000., line.cp))

    scores = list(map(score, variations))
    weights = [exp((item - max(scores)) / temperature) for item in scores]
    total = sum(weights)
    best = variations[0]
    value = None
    if best.mate is not None:
        value = 1. if best.mate > 0 else -1.
    elif best.cp is not None:
        value = tanh(best.cp / 600.)
    return tuple(item.move for item in variations), tuple(item / total for item in weights), value
