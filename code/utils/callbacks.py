from __future__ import annotations

import torch
from transformers import TrainerCallback


class TrainLossEarlyStopCallback(TrainerCallback):
    """Stop training once logged training loss drops below a configured threshold."""

    def __init__(self, threshold: float) -> None:
        self.threshold = float(threshold)

    def on_log(self, args, state, control, logs=None, **kwargs):
        del args, kwargs
        if self.threshold <= 0.0:
            return control

        should_stop = False
        if isinstance(logs, dict) and "loss" in logs:
            try:
                loss_val = float(logs["loss"])
                if loss_val < self.threshold:
                    should_stop = True
            except (TypeError, ValueError):
                should_stop = False

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            device = torch.device(
                f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
            )
            flag = torch.tensor([1 if should_stop else 0], dtype=torch.int32, device=device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            should_stop = bool(flag.item() > 0)

        if should_stop:
            is_rank0 = True
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                is_rank0 = torch.distributed.get_rank() == 0
            if is_rank0:
                print(
                    f"[early_stop] step={state.global_step}: train loss={logs.get('loss') if isinstance(logs, dict) else 'N/A'} "
                    f"< threshold={self.threshold}; saving checkpoint and stopping training.",
                    flush=True,
                )
            control.should_save = True
            control.should_training_stop = True
        return control
