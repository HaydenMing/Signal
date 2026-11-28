"""Residual policy/value network and portable checkpoint inference."""

from dataclasses import asdict, dataclass
import json
from math import sqrt
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from xiangqi.game import Move, MoveRequest, Position
from .encoding import ACTION_COUNT, INPUT_PLANES, KINDS, RULESET, LearningRules, action_index, oriented, SearchState
from .mcts import search_batch

CHECKPOINT_VERSION = 1


def encode_batch(samples: list[tuple[Position, int]]) -> torch.Tensor:
    planes = torch.zeros((len(samples), INPUT_PLANES, 10, 9), dtype=torch.float32)
    indices: list[tuple[int, int, int, int]] = []
    for index, (position, repeats) in enumerate(samples):
        planes[index, 14].fill_(min(2, repeats) / 2)
        for square, piece in position.pieces():
            row, col = oriented(square, position.turn)
            channel = KINDS.index(piece.kind) + (0 if piece.side is position.turn else 7)
            indices.append((index, channel, row, col))
    if indices:
        planes[tuple(zip(*indices))] = 1.
    return planes


@dataclass(frozen=True)
class ModelConfig:
    channels: int = 64
    blocks: int = 6
    policy_channels: int = 32

    def __post_init__(self):
        if not all(type(x) is int and x > 0 for x in (self.channels, self.blocks, self.policy_channels)):
            raise ValueError("网络宽度和残差块数量必须为正整数")


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return (x + self.layers(x)).relu()


class PolicyValueNet(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        width = config.channels
        self.trunk = nn.Sequential(
            nn.Conv2d(INPUT_PLANES, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
            *(ResidualBlock(width) for _ in range(config.blocks)),
        )
        self.policy = nn.Conv2d(width, 2 * config.policy_channels, 1)
        self.pair_bias = nn.Parameter(torch.zeros(90, 90))
        self.value = nn.Sequential(
            nn.Conv2d(width, 8, 1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 90, width),
            nn.ReLU(), nn.Linear(width, 1), nn.Tanh(),
        )

    def forward(self, planes):
        features = self.trunk(planes)
        source, target = self.policy(features).flatten(2).chunk(2, dim=1)
        pair = (source.transpose(1, 2) @ target) / sqrt(self.config.policy_channels)
        logits = (pair + self.pair_bias).reshape(-1, ACTION_COUNT)
        return logits, self.value(features).squeeze(-1)


def save_checkpoint(path: Path, model: PolicyValueNet, *, epoch: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    metadata = {"version": str(CHECKPOINT_VERSION), "rules": RULESET,
                "config": json.dumps(asdict(model.config)), "epoch": str(epoch)}
    tensors = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    save_file(tensors, partial, metadata=metadata)
    partial.replace(path)


def get_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("请选择 cpu、cuda 或 cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用。请在 NVIDIA 训练机上使用支持 CUDA 的 PyTorch。")
    return device


def load_checkpoint(path: Path, device: torch.device) -> tuple[PolicyValueNet, int]:
    with safe_open(path, framework="pt", device="cpu") as data:
        metadata = data.metadata() or {}
        if metadata.get("version") != str(CHECKPOINT_VERSION) or metadata.get("rules") != RULESET:
            raise ValueError("checkpoint 格式或规则版本与当前程序不兼容")
        model = PolicyValueNet(ModelConfig(**json.loads(metadata["config"])))
        model.load_state_dict({name: data.get_tensor(name) for name in data.keys()})
        epoch = int(metadata["epoch"])
    return model.to(device).eval(), epoch


class TorchEvaluator:
    def __init__(self, model: PolicyValueNet):
        self.model = model
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def __call__(self, batch: list[tuple[SearchState, tuple[Move, ...]]]) -> list[tuple[list[float], float]]:
        planes = encode_batch([(state.position, state.repetitions) for state, _ in batch])
        logits, values = self.model(planes.to(self.device))
        logits, values = logits.cpu(), values.cpu()
        actions = [[action_index(move, state.position.turn) for move in moves] for state, moves in batch]
        width = max(map(len, actions))
        indices = torch.tensor([row + [0] * (width - len(row)) for row in actions])
        scores = logits.gather(1, indices).tolist()
        return [(row[:len(moves)], value) for row, moves, value in zip(scores, actions, values.tolist())]


class NeuralAgent:
    def __init__(self, model: PolicyValueNet, simulations: int = 64):
        self.evaluate = TorchEvaluator(model.eval())
        self.simulations = simulations

    @classmethod
    def from_checkpoint(cls, path: Path, *, simulations: int = 64, device: str = "cpu") -> "NeuralAgent":
        target = get_device(device)
        if target.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        model, epoch = load_checkpoint(path, target)
        agent = cls(model, simulations)
        agent.epoch = epoch
        return agent

    def choose_move(self, request: MoveRequest) -> Move | None:
        if not request.legal_moves:
            return None
        state = SearchState.from_snapshot(request.snapshot)
        result, = search_batch([state], LearningRules(), self.evaluate, simulations=self.simulations)
        if result.best_move not in request.legal_moves:
            raise ValueError("模型搜索和界面合法走法不一致")
        return result.best_move
