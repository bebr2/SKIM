from __future__ import annotations

import inspect
import os
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import Trainer, TrainingArguments

from config.settings import Settings, get_trainability
from data.collators import ReconstructionCollator
from data.reconstruction import ReconstructionDataset
from models.skim_model import SKIMModel
from utils.callbacks import TrainLossEarlyStopCallback
from utils.k_schedule import pick_ks_for_case
from utils.prompts import (
    build_chat_template_user_shell_ids,
    stage1_prompt,
)


class Stage1ReconstructionTrainer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = SKIMModel(
            compressor_model=settings.compressor_model,
            llm_model=settings.llm_model,
            max_q=max(settings.k_values),
            projector_layers=settings.projector_layers,
            projector_hidden=settings.projector_hidden,
            compressor_use_chat_shell=True,
            torch_dtype=(torch.bfloat16 if settings.bf16 else None),
        )
        self.trainability = get_trainability(self.settings)
        self._configure_trainability()

        if settings.stage1_checkpoint:
            checkpoint_dir = settings.stage1_checkpoint
            if os.path.isdir(checkpoint_dir):
                print(f"[stage1] Loading checkpoint from {checkpoint_dir}", flush=True)
                llm_path = os.path.join(checkpoint_dir, "llm", "model.safetensors")
                load_llm = os.path.exists(llm_path)
                self.model.load_modular_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    load_llm=load_llm,
                    load_compressor=True,
                    strict=False,
                )
            else:
                print(f"[stage1] WARNING: STAGE1_CHECKPOINT={checkpoint_dir} is not a valid directory", flush=True)

    def _configure_trainability(self) -> None:
        t = self.trainability
        self.model.freeze_llm(not t.train_llm)
        self.model.freeze_compressor(not t.train_compressor)
        self.model.freeze_q(not t.train_q)
        self.model.freeze_projector(not t.train_projector)

    def build_dataloader(self, train: bool) -> DataLoader:
        path = self.settings.stage1_train_path if train else self.settings.stage1_val_path
        dataset = ReconstructionDataset(path)
        collator = ReconstructionCollator(
            tokenizer=self.model.compressor.tokenizer,
            max_length=self.settings.max_length,
        )
        return DataLoader(
            dataset,
            batch_size=self.settings.batch_size,
            shuffle=train,
            collate_fn=collator,
        )

    def run(self) -> None:
        train_loader = self.build_dataloader(train=True)
        eval_loader = self.build_dataloader(train=False)
        worker_count = min(4, os.cpu_count() or 1)

        _fmt_kwargs = (
            {"save_safetensors": True}
            if "save_safetensors" in inspect.signature(TrainingArguments.__init__).parameters
            else {}
        )

        args = TrainingArguments(
            output_dir=os.path.join(self.settings.output_dir, "stage1_reconstruction"),
            num_train_epochs=self.settings.epochs,
            learning_rate=self.settings.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=self.settings.lr_warmup_ratio,
            weight_decay=self.settings.weight_decay,
            per_device_train_batch_size=self.settings.batch_size,
            per_device_eval_batch_size=self.settings.batch_size,
            gradient_accumulation_steps=self.settings.grad_acc,
            bf16=self.settings.bf16,
            gradient_checkpointing=self.settings.gradient_checkpointing,
            run_name=self.settings.run_name,
            logging_strategy="steps",
            logging_steps=self.settings.logging_steps,
            eval_strategy=self.settings.eval_strategy,
            eval_steps=self.settings.eval_steps if self.settings.eval_strategy == "steps" else None,
            save_strategy=self.settings.save_strategy,
            save_steps=self.settings.save_steps if self.settings.save_strategy == "steps" else None,
            save_total_limit=self.settings.save_total_limit if self.settings.save_total_limit > 0 else None,
            **_fmt_kwargs,
            save_only_model=True,
            report_to=["wandb"] if self.settings.log_wandb else [],
            deepspeed=self.settings.deepspeed_config if self.settings.use_deepspeed else None,
            dataloader_num_workers=worker_count,
            dataloader_pin_memory=True,
            dataloader_persistent_workers=(worker_count > 0),
        )

        model = self.model

        class _WrappedTrainer(Trainer):
            def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
                del _internal_call
                target_dir = output_dir or self.args.output_dir

                if self.is_deepspeed_enabled:
                    state_dict = self.accelerator.get_state_dict(self.deepspeed)
                else:
                    state_dict = self.accelerator.get_state_dict(self.model)

                if not self.args.should_save:
                    return

                real_model = self.model.module if hasattr(self.model, "module") else self.model
                real_model.save_modular_checkpoint(
                    checkpoint_dir=target_dir,
                    include_llm=bool(self.args.train_llm),
                    state_dict=state_dict,
                    metadata={
                        "compressor_model": self.args.compressor_model,
                        "llm_model": self.args.llm_model,
                        "projector_layers": self.args.projector_layers,
                        "projector_hidden": self.args.projector_hidden,
                        "k_values": self.args.k_values,
                    },
                )

            def prediction_step(
                self,
                model,
                inputs: dict[str, Any],
                prediction_loss_only: bool,
                ignore_keys: list[str] | None = None,
            ):
                del prediction_loss_only, ignore_keys
                with torch.no_grad():
                    with self.compute_loss_context_manager():
                        loss, _ = self.compute_loss(model, inputs, return_outputs=True)

                    if loss is not None:
                        loss = loss.mean().detach()

                return (loss, None, None)

            def compute_loss(self, model, inputs: dict[str, Any], return_outputs: bool = False, **kwargs):
                del kwargs
                real_model = model.module if hasattr(model, "module") else model

                doc_ids = inputs["doc_input_ids"].to(real_model.llm.device)
                doc_mask = inputs["doc_attention_mask"].to(real_model.llm.device)
                prefix = stage1_prompt()
                tokenizer = real_model.llm_tokenizer
                llm_device = real_model.llm.device

                selected_ks = pick_ks_for_case(
                    k_values=self.args.k_values,
                    strategy=self.args.k_strategy,
                )

                if not hasattr(self, "_stage1_shell_ids"):
                    self._stage1_shell_ids = build_chat_template_user_shell_ids(tokenizer)
                shell_prefix_ids, shell_suffix_ids = self._stage1_shell_ids
                emb_layer = real_model.llm.get_input_embeddings()

                shell_prefix_embeds = None
                if shell_prefix_ids:
                    shell_prefix_t = torch.tensor(shell_prefix_ids, device=llm_device, dtype=torch.long).unsqueeze(0)
                    shell_prefix_embeds = emb_layer(shell_prefix_t)

                shell_suffix_embeds = None
                if shell_suffix_ids:
                    shell_suffix_t = torch.tensor(shell_suffix_ids, device=llm_device, dtype=torch.long).unsqueeze(0)
                    shell_suffix_embeds = emb_layer(shell_suffix_t)

                if not hasattr(self, "_stage1_prompt_ids"):
                    self._stage1_prompt_ids = tokenizer.encode(f" {prefix}", add_special_tokens=False)
                prompt_ids = self._stage1_prompt_ids
                prompt_embeds = None
                if prompt_ids:
                    prompt_t = torch.tensor(prompt_ids, device=llm_device, dtype=torch.long).unsqueeze(0)
                    prompt_embeds = emb_layer(prompt_t)

                target_text = real_model.compressor.tokenizer.batch_decode(doc_ids, skip_special_tokens=True)
                target_text = [text + tokenizer.eos_token for text in target_text]

                llm_max_positions = int(
                    getattr(real_model.llm.config, "max_position_embeddings", int(self.args.max_length))
                )
                max_total_positions = min(int(self.args.max_length), llm_max_positions)
                max_context_len = max(1, max_total_positions - 1)

                t = tokenizer(
                    target_text,
                    add_special_tokens=False,
                    padding=True,
                    truncation=True,
                    max_length=max_total_positions,
                    return_tensors="pt",
                ).to(llm_device)
                target_embeds = emb_layer(t["input_ids"])
                target_labels = t["input_ids"].clone()
                if tokenizer.pad_token_id is not None:
                    target_labels[target_labels == tokenizer.pad_token_id] = -100

                max_k = selected_ks[-1]
                soft_all = real_model.projector(real_model.compressor(doc_ids, doc_mask, k=max_k))
                bsz = soft_all.size(0)

                losses = []
                out = None
                for k in selected_ks:
                    soft = soft_all[:, :k, :]

                    context_parts = []
                    if shell_prefix_embeds is not None:
                        context_parts.append(shell_prefix_embeds.expand(bsz, -1, -1))
                    context_parts.append(soft)
                    if prompt_embeds is not None:
                        context_parts.append(prompt_embeds.expand(bsz, -1, -1))
                    if shell_suffix_embeds is not None:
                        context_parts.append(shell_suffix_embeds.expand(bsz, -1, -1))

                    context_embeds = torch.cat(context_parts, dim=1)
                    if context_embeds.size(1) > max_context_len:
                        context_embeds = context_embeds[:, :max_context_len, :]

                    target_len_allowed = max(1, max_total_positions - int(context_embeds.size(1)))
                    target_embeds_k = target_embeds[:, :target_len_allowed, :]
                    target_mask_k = t["attention_mask"][:, :target_len_allowed]
                    target_labels_k = target_labels[:, :target_len_allowed]

                    input_embeds = torch.cat([context_embeds, target_embeds_k], dim=1)
                    context_mask = torch.ones((bsz, context_embeds.size(1)), device=llm_device, dtype=torch.long)
                    mask = torch.cat([context_mask, target_mask_k], dim=1)
                    ignore = torch.full((bsz, context_embeds.size(1)), -100, device=llm_device)
                    labels = torch.cat([ignore, target_labels_k], dim=1)

                    out = real_model.llm_forward_with_embeds(
                        input_embeds=input_embeds,
                        attention_mask=mask,
                        labels=labels,
                    )
                    losses.append(out.loss)

                loss = torch.stack(losses).mean()
                return (loss, out) if return_outputs else loss

        args.k_values = self.settings.k_values  # type: ignore[attr-defined]
        args.k_strategy = self.settings.k_strategy  # type: ignore[attr-defined]
        args.train_llm = self.trainability.train_llm  # type: ignore[attr-defined]
        args.compressor_model = self.settings.compressor_model  # type: ignore[attr-defined]
        args.llm_model = self.settings.llm_model  # type: ignore[attr-defined]
        args.projector_layers = self.settings.projector_layers  # type: ignore[attr-defined]
        args.projector_hidden = self.settings.projector_hidden  # type: ignore[attr-defined]
        args.max_length = self.settings.max_length  # type: ignore[attr-defined]

        trainer = _WrappedTrainer(
            model=model,
            args=args,
            train_dataset=train_loader.dataset,
            eval_dataset=eval_loader.dataset if self.settings.eval_strategy != "no" else None,
            data_collator=train_loader.collate_fn,
        )
        if self.settings.train_loss_early_stop_threshold > 0.0:
            trainer.add_callback(TrainLossEarlyStopCallback(self.settings.train_loss_early_stop_threshold))
        trainer.train()
