"""Generate data from Pikafish or self-play, and run paired evaluation games."""

from dataclasses import dataclass, field
from functools import partial
import json
import random

from xiangqi.game import Move, Position, Side
from .encoding import LearningRules, SearchState
from .mcts import SearchResult, search_batch
from .parallel import search_batches
from .records import example, write_examples
from .teacher import UciTeacher, teacher_targets


def _opening(rules: LearningRules, rng: random.Random, plies: int) -> tuple[SearchState, list[Move]]:
    state = SearchState(Position.initial())
    line = []
    for _ in range(plies):
        moves, _ = rules.inspect(state)
        if not moves:
            break
        line.append(rng.choice(moves))
        state = state.after(line[-1], rules)
    return state, line


def _report(**fields):
    print(json.dumps(fields), flush=True)


def run_teacher(args):
    rng = random.Random(args.seed)
    rules = LearningRules()
    samples = 0
    with UciTeacher([str(args.engine.resolve())], multipv=args.multipv, threads=args.threads,
                    net=args.net, timeout=args.timeout) as teacher, write_examples(args.out) as write:
        for number in range(1, args.games + 1):
            teacher.new_game()
            state, line = _opening(rules, rng, args.opening_plies)
            for _ in range(args.max_plies - len(line)):
                legal, _ = rules.inspect(state)
                if not legal:
                    break
                variations = teacher.analyse(Position.initial(), line, nodes=args.nodes)
                if not variations:
                    # The teacher can adjudicate a history before this project's rules do.
                    break
                choices, weights, value = teacher_targets(variations, legal, temperature=args.temperature)
                write(example(state, legal, choices, weights, value))
                samples += 1
                line.append(rng.choices(choices, weights=weights, k=1)[0])
                state = state.after(line[-1], rules)
            _report(teacher_games=number, samples=samples)
        if not samples:
            raise RuntimeError("皮卡鱼标注没有生成任何样本")


@dataclass
class Episode:
    state: SearchState
    rows: list[tuple[Side, dict]] = field(default_factory=list)


def _distribution(result: SearchResult) -> tuple[float, ...]:
    total = sum(result.visits)
    return tuple(value / total for value in result.visits) if total else result.priors


def _selfplay_worker(args):
    from .network import TorchEvaluator, get_device, load_checkpoint

    model, epoch = load_checkpoint(args.model, get_device(args.device))
    return partial(_selfplay_batch, args, LearningRules(), TorchEvaluator(model), epoch)


def _selfplay_batch(args, rules, evaluate, epoch, count, rng):
    games = [Episode(_opening(rules, rng, args.opening_plies)[0]) for _ in range(count)]
    active = games
    rows = []
    cutoff = 0
    while active:
        running = []
        for game in active:
            _, status = rules.inspect(game.state)
            if not status.finished and len(game.state.previous) < args.max_plies:
                running.append(game)
                continue
            cutoff += not status.finished
            for side, row in game.rows:
                if status.finished:
                    row["value"] = 0. if status.winner is None else (1. if status.winner is side else -1.)
                rows.append(row)
        results = search_batch([game.state for game in running], rules, evaluate,
                               simulations=args.simulations, root_noise=rng)
        for game, result in zip(running, results):
            state = game.state
            weights = _distribution(result)
            game.rows.append((state.position.turn, example(state, result.moves, result.moves, weights, None)))
            move = (rng.choices(result.moves, weights=weights, k=1)[0]
                    if len(game.rows) <= args.sample_plies else result.best_move)
            game.state = state.after(move, rules)
        active = running
    return count, cutoff, rows, epoch


def run_selfplay(args):
    samples, completed, cutoff = 0, 0, 0
    with write_examples(args.out) as write:
        batches = search_batches(args, total=args.games, batch_size=args.batch_games, factory=_selfplay_worker)
        for count, truncated, rows, epoch in batches:
            for row in rows:
                write(row)
            completed += count
            cutoff += truncated
            samples += len(rows)
            _report(selfplay_games=completed, cutoff_games=cutoff, samples=samples, model_epoch=epoch)
        if not samples:
            raise RuntimeError("自博弈没有生成训练样本")


def _arena_worker(args):
    from .network import TorchEvaluator, get_device, load_checkpoint

    device = get_device(args.device)
    challenger, challenger_epoch = load_checkpoint(args.model, device)
    opponent, opponent_epoch = load_checkpoint(args.opponent, device)
    evaluators = tuple(TorchEvaluator(model) for model in (challenger, opponent))
    return partial(_arena_batch, args, LearningRules(), evaluators, (challenger_epoch, opponent_epoch))


def _arena_batch(args, rules, evaluators, epochs, count, rng):
    scores = {"win": 0, "draw": 0, "loss": 0, "cutoff": 0}
    active = []
    for _ in range(count):
        opening, _ = _opening(rules, rng, args.opening_plies)
        active.extend((side, opening) for side in Side)
    while active:
        playing = [[], []]
        for side, state in active:
            _, status = rules.inspect(state)
            if status.finished:
                scores["draw" if status.winner is None else ("win" if side is status.winner else "loss")] += 1
            elif len(state.previous) >= args.max_plies:
                scores["cutoff"] += 1
            else:
                playing[int(side is not state.position.turn)].append((side, state))
        active = []
        for group, evaluate, budget in zip(playing, evaluators, (args.simulations, args.opponent_simulations)):
            results = search_batch([state for _, state in group], rules, evaluate, simulations=budget)
            active.extend((side, state.after(result.best_move, rules)) for (side, state), result in zip(group, results))
    return count, scores, epochs


def run_arena(args):
    scores = {"win": 0, "draw": 0, "loss": 0, "cutoff": 0}
    completed = 0
    for count, results, (challenger_epoch, opponent_epoch) in search_batches(
        args, total=args.pairs, batch_size=args.batch_pairs, factory=_arena_worker,
    ):
        completed += count
        for key, value in results.items():
            scores[key] += value
        _report(pairs=completed, **scores)
    total = 2 * args.pairs
    _report(challenger_epoch=challenger_epoch, opponent_epoch=opponent_epoch, games=total,
            score=(scores["win"] + .5 * (scores["draw"] + scores["cutoff"])) / total, **scores)
