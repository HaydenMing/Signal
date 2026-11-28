"""Remote pipeline command line."""

import argparse
from math import isfinite
from pathlib import Path

from .episodes import run_arena, run_selfplay, run_teacher


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def positive(value: str) -> int:
    number = nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def _train(args):
    from .train import run_training
    run_training(args)


def _positions(parser):
    parser.add_argument("--opening-plies", type=nonnegative, default=4)
    parser.add_argument("--max-plies", type=positive, default=240)


def _generation(parser):
    _positions(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=positive, default=64)


def main() -> int:
    parser = argparse.ArgumentParser(description="Xiangqi teacher, policy/value training, self-play and evaluation")
    commands = parser.add_subparsers(dest="command", required=True)

    teach = commands.add_parser("teach", help="generate data with a Pikafish executable")
    _generation(teach)
    teach.add_argument("--engine", type=Path, required=True)
    teach.add_argument("--net", type=Path, help="optional Pikafish EvalFile")
    teach.add_argument("--nodes", type=positive, default=40000)
    teach.add_argument("--multipv", type=positive, default=4)
    teach.add_argument("--threads", type=positive, default=1)
    teach.add_argument("--temperature", type=positive_float, default=80.)
    teach.add_argument("--timeout", type=positive_float, default=60.)
    teach.set_defaults(run=run_teacher)

    train = commands.add_parser("train", help="train or fine-tune a model and export a checkpoint")
    train.add_argument("--data", nargs="+", type=Path, required=True)
    train.add_argument("--validation", nargs="+", type=Path)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--init", type=Path, help="optional starting checkpoint")
    train.add_argument("--epochs", type=positive, default=5)
    train.add_argument("--batch-size", type=positive, default=128)
    train.add_argument("--workers", type=nonnegative, default=2)
    train.add_argument("--cpu-threads", type=positive, help="PyTorch intra-op threads when training on CPU")
    train.add_argument("--channels", type=positive, default=64)
    train.add_argument("--blocks", type=positive, default=6)
    train.add_argument("--lr", type=positive_float, default=0.001)
    train.add_argument("--weight-decay", type=positive_float, default=.0001)
    train.add_argument("--value-weight", type=positive_float, default=1.)
    train.add_argument("--no-amp", action="store_true")
    train.set_defaults(run=_train)

    selfplay = commands.add_parser("selfplay", help="generate batched MCTS self-play data")
    _generation(selfplay)
    selfplay.add_argument("--model", type=Path, required=True)
    selfplay.add_argument("--simulations", type=positive, default=64)
    selfplay.add_argument("--batch-games", type=positive, default=32)
    selfplay.add_argument("--sample-plies", type=nonnegative, default=24)
    selfplay.set_defaults(run=run_selfplay)

    arena = commands.add_parser("arena", help="compare two checkpoints in color-swapped opening pairs")
    _positions(arena)
    arena.add_argument("--model", type=Path, required=True)
    arena.add_argument("--opponent", type=Path, required=True)
    arena.add_argument("--simulations", type=nonnegative, default=64)
    arena.add_argument("--opponent-simulations", type=nonnegative, default=64)
    arena.add_argument("--pairs", type=positive, default=32)
    arena.add_argument("--batch-pairs", type=positive, default=8)
    arena.set_defaults(run=run_arena)

    for operation in (selfplay, arena):
        operation.add_argument("--search-workers", type=positive, default=1,
                               help="number of independent CPU search processes")

    for operation in (teach, train, selfplay, arena):
        operation.add_argument("--seed", type=nonnegative, default=42)
        if operation is not teach:
            operation.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if getattr(args, "search_workers", 1) > 1 and args.device != "cpu":
        parser.error("--search-workers > 1 requires --device cpu")
    if hasattr(args, "opening_plies") and args.opening_plies >= args.max_plies:
        parser.error("--opening-plies must be smaller than --max-plies")
    if args.command == "train" and args.out.resolve() in {p.resolve() for p in args.data + (args.validation or [])}:
        parser.error("--out cannot overwrite a training or validation input")
    if args.command == "selfplay" and args.out.resolve() == args.model.resolve():
        parser.error("--out cannot overwrite the model")
    try:
        args.run(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{args.command}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
