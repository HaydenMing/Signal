"""Policy-guided tree search with one inference batch across independent games."""

from dataclasses import dataclass, field
from math import exp, isfinite, sqrt
import random
from typing import Callable, Sequence

from xiangqi.game import Move
from .encoding import LearningRules, SearchState

Evaluation = Callable[[list[tuple[SearchState, tuple[Move, ...]]]], list[tuple[list[float], float]]]


@dataclass
class Node:
    state: SearchState | None
    prior: float = 1.
    visits: int = 0
    total: float = 0.
    children: dict[Move, "Node"] = field(default_factory=dict)
    terminal: float | None = None


@dataclass(frozen=True)
class SearchResult:
    moves: tuple[Move, ...]
    visits: tuple[int, ...]
    priors: tuple[float, ...]

    @property
    def best_move(self) -> Move | None:
        if not self.moves:
            return None
        index = max(range(len(self.moves)), key=lambda i: (self.visits[i], self.priors[i]))
        return self.moves[index]


def _expand(nodes: list[Node], rules: LearningRules, evaluate: Evaluation) -> list[float]:
    values = [0.] * len(nodes)
    requests, indices = [], []
    for index, node in enumerate(nodes):
        if node.terminal is None:
            moves, status = rules.inspect(node.state)
            if moves:
                requests.append((node.state, moves))
                indices.append(index)
                continue
            if status.winner is None:
                node.terminal = 0.
            else:
                node.terminal = 1. if status.winner is node.state.position.turn else -1.
        values[index] = node.terminal
    if requests:
        predictions = evaluate(requests)
        for index, (_, moves), (logits, value) in zip(indices, requests, predictions, strict=True):
            if len(logits) != len(moves) or not all(map(isfinite, logits)) or not isfinite(value):
                raise ValueError("模型返回了无效的棋局评估")
            node = nodes[index]
            peak = max(logits)
            weights = [exp(score - peak) for score in logits]
            total = sum(weights)
            node.children = {move: Node(None, weight / total)
                             for move, weight in zip(moves, weights)}
            values[index] = max(-1., min(1., value))
    return values


def _path(root: Node, rules: LearningRules, c_puct: float) -> list[Node]:
    path = [root]
    while path[-1].children:
        node = path[-1]
        bonus = c_puct * sqrt(max(1, node.visits))

        def score(child: Node) -> float:
            q = -child.total / child.visits if child.visits else 0.
            return q + bonus * child.prior / (1 + child.visits)

        move, child = max(node.children.items(), key=lambda item: score(item[1]))
        if child.state is None:
            child.state = node.state.after(move, rules)
        path.append(child)
    return path


def search_batch(states: Sequence[SearchState], rules: LearningRules, evaluate: Evaluation, *,
                 simulations: int, c_puct: float = 1.5, root_noise: random.Random | None = None) -> list[SearchResult]:
    if simulations < 0 or not isfinite(c_puct) or c_puct <= 0:
        raise ValueError("搜索次数必须非负，探索系数必须为正")
    roots = [Node(state) for state in states]
    _expand(roots, rules, evaluate)
    active = [root for root in roots if root.children]
    if root_noise is not None:
        for root in active:
            noise = [root_noise.gammavariate(.3, 1.) for _ in root.children]
            scale = sum(noise)
            for child, weight in zip(root.children.values(), noise):
                child.prior = .75 * child.prior + .25 * weight / scale
    for _ in range(simulations):
        paths = [_path(root, rules, c_puct) for root in active]
        values = _expand([path[-1] for path in paths], rules, evaluate)
        for path, value in zip(paths, values):
            for node in reversed(path):
                node.visits += 1
                node.total += value
                value = -value
    return [SearchResult(tuple(root.children), tuple(child.visits for child in root.children.values()),
                         tuple(child.prior for child in root.children.values())) for root in roots]
