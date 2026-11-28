"""Streaming policy/value training. Checkpoints exported after each epoch."""

from array import array
import json
from math import isfinite
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from xiangqi.game import Position
from .encoding import ACTION_COUNT, RULESET
from .network import ModelConfig, PolicyValueNet, encode_batch, get_device, load_checkpoint, save_checkpoint


class ExampleDataset(Dataset):
    def __init__(self, paths: list[Path]):
        self.paths = paths
        self.offsets = array("Q")
        self.files = array("I")
        self.handles = {}
        for index, path in enumerate(paths):
            with path.open("rb") as file:
                start = file.tell()
                while line := file.readline():
                    if line.strip():
                        self.files.append(index)
                        self.offsets.append(start)
                    start = file.tell()
        if not self.offsets:
            raise ValueError("没有找到训练样本")

    def __getstate__(self):
        return {**vars(self), "handles": {}}

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        file_id = self.files[index]
        if file_id not in self.handles:
            self.handles[file_id] = self.paths[file_id].open("rb")
        file = self.handles[file_id]
        file.seek(self.offsets[index])
        return json.loads(file.readline())

    def close(self):
        for file in self.handles.values():
            file.close()
        self.handles.clear()


def collate_examples(examples: list[dict]) -> tuple[torch.Tensor, ...]:
    width = max(len(row["legal"]) for row in examples)
    shape = len(examples), width
    indices = torch.zeros(shape, dtype=torch.long)
    mask = torch.zeros(shape, dtype=torch.bool)
    policy = torch.zeros(shape)
    positions, values, known = [], [], []
    for index, row in enumerate(examples):
        legal, weights, value = row["legal"], dict(row["policy"]), row["value"]
        if (row["rules"] != RULESET or not legal or len(set(legal)) != len(legal)
                or min(legal) < 0 or max(legal) >= ACTION_COUNT or not weights.keys() <= set(legal)
                or any(weight <= 0 or not isfinite(weight) for weight in weights.values())):
            raise ValueError("训练样本含有无效的规则、走法或策略")
        total = sum(weights.values())
        if not 0.99 <= total <= 1.01 or (value is not None and not -1 <= value <= 1):
            raise ValueError("策略概率应合计为 1，价值应在 [-1, 1] 内")
        positions.append((Position.from_payload(row["position"]), row["repeats"]))
        indices[index, :len(legal)] = torch.tensor(legal)
        mask[index, :len(legal)] = True
        policy[index, :len(legal)] = torch.tensor([weights.get(move, 0.) / total for move in legal])
        values.append(0. if value is None else value)
        known.append(value is not None)
    return encode_batch(positions), indices, mask, policy, torch.tensor(values), torch.tensor(known)


def policy_value_loss(model, batch) -> tuple[torch.Tensor, torch.Tensor]:
    planes, indices, mask, policy, value, known = batch
    logits, estimates = model(planes)
    legal_logits = logits.gather(1, indices).float().masked_fill(~mask, torch.finfo(torch.float32).min)
    policy_loss = -(policy * legal_logits.log_softmax(dim=1)).sum(dim=1).mean()
    value_loss = ((estimates.float() - value).square() * known).sum() / known.sum().clamp_min(1)
    return policy_loss, value_loss


def _loader(paths, args, shuffle, device):
    return DataLoader(ExampleDataset(paths), batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, pin_memory=device.type == "cuda", collate_fn=collate_examples,
                      persistent_workers=args.workers > 0)


def run_training(args):
    device = get_device(args.device)
    if device.type == "cpu" and args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    cuda_amp = device.type == "cuda" and not args.no_amp
    amp_dtype = torch.float16
    if cuda_amp:
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported():
                amp_dtype = torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda_amp and amp_dtype == torch.float16)
    if args.init is not None:
        model, epoch = load_checkpoint(args.init, device)
    else:
        model = PolicyValueNet(ModelConfig(channels=args.channels, blocks=args.blocks)).to(device)
        epoch = 0
    train = _loader(args.data, args, True, device)
    valid = _loader(args.validation, args, False, device) if args.validation else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def run_epoch(loader, training):
        model.train(training)
        loss_sum = torch.zeros(2, device=device)
        count = 0
        with torch.set_grad_enabled(training):
            for batch in loader:
                batch = tuple(tensor.to(device, non_blocking=True) for tensor in batch)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=cuda_amp):
                    p_loss, v_loss = policy_value_loss(model, batch)
                    loss = p_loss + args.value_weight * v_loss
                size = batch[0].shape[0]
                loss_sum += size * torch.stack((p_loss.detach(), v_loss.detach()))
                count += size
                if training:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
        return [round(x, 6) for x in (loss_sum / count).tolist()]

    try:
        for current in range(epoch + 1, epoch + args.epochs + 1):
            report = {"epoch": current, "train_policy_value_loss": run_epoch(train, True)}
            if valid is not None:
                report["validation_policy_value_loss"] = run_epoch(valid, False)
            save_checkpoint(args.out, model, epoch=current)
            print(json.dumps(report), flush=True)
    finally:
        train.dataset.close()
        if valid is not None:
            valid.dataset.close()
