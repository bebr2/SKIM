from __future__ import annotations

import inspect
import json
import math
import os
import re
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import Trainer, TrainingArguments

try:
    from safetensors.torch import load_file as load_safetensors_file
except Exception:  # pragma: no cover
    load_safetensors_file = None

from config.settings import Settings, get_trainability
from data.collators import SkillQACollator
from data.skill_qa import SkillQADataset
from models.skim_model import SKIMModel
from utils.callbacks import TrainLossEarlyStopCallback
from utils.k_schedule import pick_ks_for_case
from utils.prompts import (
    build_chat_prompt_embeds_from_system_and_user_segments,
    build_chat_template_system_user_shell_ids,
)


class SkillQATrainer:
    _SKILL_TAG_PATTERN = re.compile(r"<skill>\s*(.*?)\s*</skill>", re.IGNORECASE | re.DOTALL)

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.trainability = get_trainability(self.settings)
        self.model = SKIMModel(
            compressor_model=settings.compressor_model,
            llm_model=settings.llm_model,
            max_q=max(settings.k_values),
            projector_layers=settings.projector_layers,
            projector_hidden=settings.projector_hidden,
            compressor_use_chat_shell=True,
            torch_dtype=(torch.bfloat16 if settings.bf16 else None),
        )
        self._load_prior_stage_weights()
        self._configure_lora_if_needed()
        self._configure_trainability()

    def _parse_user_segments(self, user_text: str) -> list[tuple[str, str]]:
        segments: list[tuple[str, str]] = []
        cursor = 0

        for match in self._SKILL_TAG_PATTERN.finditer(user_text):
            if match.start() > cursor:
                segments.append(("text", user_text[cursor : match.start()]))

            skill_spec = match.group(1).strip()
            if skill_spec:
                segments.append(("skill", skill_spec))
            else:
                segments.append(("text", match.group(0)))
            cursor = match.end()

        if cursor < len(user_text):
            segments.append(("text", user_text[cursor:]))

        if not segments:
            segments.append(("text", user_text))
        return segments

    @staticmethod
    def _ensure_skill_map(raw_skill_map: Any) -> dict[str, Any]:
        if not isinstance(raw_skill_map, dict):
            return {}
        return {str(key): value for key, value in raw_skill_map.items()}

    @staticmethod
    def _value_to_text(value: Any) -> str:
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False)

    def _resolve_skill_text_from_sample(self, skill_spec: str, sample_meta: dict[str, Any]) -> str:
        clean_spec = skill_spec.strip()
        if not clean_spec:
            raise ValueError("Encountered empty <skill>...</skill> tag")

        skill_map = self._ensure_skill_map(sample_meta.get("skill_map"))
        if clean_spec in skill_map:
            return self._value_to_text(skill_map[clean_spec])

        if "." in clean_spec:
            skill_id, field = clean_spec.split(".", 1)
            if skill_id in skill_map:
                value = skill_map[skill_id]
                if isinstance(value, dict):
                    if field in value:
                        return self._value_to_text(value[field])
                    if "content" in value:
                        return self._value_to_text(value["content"])
                if field == "content":
                    return self._value_to_text(value)

        source_name = str(sample_meta.get("source_name", "unknown"))
        record_id = str(sample_meta.get("record_id", "unknown"))
        round_index = sample_meta.get("round_index", "-")
        available_keys = sorted(skill_map.keys())
        raise KeyError(
            "Cannot resolve skill tag in sample metadata: "
            f"spec='{clean_spec}', source='{source_name}', record_id='{record_id}', "
            f"round_index='{round_index}', skill_map_keys={available_keys[:10]}"
        )

    def _materialize_user_text(self, user_text: str, sample_meta: dict[str, Any]) -> str:
        chunks: list[str] = []
        for kind, value in self._parse_user_segments(user_text):
            if kind == "text":
                chunks.append(value)
                continue
            chunks.append(self._resolve_skill_text_from_sample(value, sample_meta))
        return "".join(chunks)

    def _split_multi_skill_slot(
        self,
        user_text: str,
        sample_meta: dict[str, Any],
    ) -> tuple[str, list[str], str]:
        segments = self._parse_user_segments(user_text)
        skill_positions = [idx for idx, (kind, _) in enumerate(segments) if kind == "skill"]
        skill_texts: list[str] = []

        if not skill_positions:
            source_name = str(sample_meta.get("source_name", "unknown"))
            record_id = str(sample_meta.get("record_id", "unknown"))
            round_index = sample_meta.get("round_index", "-")
            raise ValueError(
                "Each skill_qa sample must contain at least one <skill> tag, "
                f"source='{source_name}', record_id='{record_id}', round_index='{round_index}'"
            )

        for pos_idx, seg_idx in enumerate(skill_positions):
            _, skill_spec = segments[seg_idx]
            block_text = self._resolve_skill_text_from_sample(skill_spec, sample_meta)

            if pos_idx < len(skill_positions) - 1:
                next_skill_idx = skill_positions[pos_idx + 1]
                bridge_text = "".join(
                    value
                    for inner_idx, (kind, value) in enumerate(segments)
                    if kind == "text" and seg_idx < inner_idx < next_skill_idx
                )
                if not bridge_text:
                    bridge_text = "\n\n"
                block_text += bridge_text

            skill_texts.append(block_text)

        first_skill_idx = skill_positions[0]
        last_skill_idx = skill_positions[-1]
        prefix_text = "".join(
            value
            for idx, (kind, value) in enumerate(segments)
            if kind == "text" and idx < first_skill_idx
        )
        suffix_text = "".join(
            value
            for idx, (kind, value) in enumerate(segments)
            if kind == "text" and idx > last_skill_idx
        )
        return prefix_text, skill_texts, suffix_text

    def _load_prior_stage_weights(self) -> None:
        checkpoint_dir = None
        checkpoint_name = ""
        explicit = self.settings.prior_checkpoint.strip()
        if explicit:
            resolved = self._resolve_latest_checkpoint_dir(explicit)
            if resolved is not None:
                checkpoint_dir = resolved
            elif os.path.isdir(explicit):
                checkpoint_dir = explicit
            checkpoint_name = "prior"
        else:
            prior_names = (
                ["stage2_warmup", "stage1_reconstruction"]
                if self.settings.stage == "stage3_alignment"
                else ["stage1_reconstruction"]
            )
            for name in prior_names:
                root = os.path.join(self.settings.output_dir, name)
                checkpoint_dir = self._resolve_latest_checkpoint_dir(root)
                if checkpoint_dir is None and os.path.isdir(root):
                    checkpoint_dir = root
                if checkpoint_dir is not None:
                    checkpoint_name = name
                    break

        is_rank0 = True
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            is_rank0 = torch.distributed.get_rank() == 0

        if checkpoint_dir is None:
            if is_rank0:
                print(f"[{self.settings.stage}] No prior checkpoint found, training from scratch", flush=True)
            return

        if os.path.exists(checkpoint_dir):
            modular_compressor = os.path.join(checkpoint_dir, "compressor", "model.safetensors")
            modular_qp = os.path.join(checkpoint_dir, "q_projector", "model.safetensors")
            if os.path.exists(modular_compressor) and os.path.exists(modular_qp):
                if is_rank0:
                    print(f"[{self.settings.stage}] Loading {checkpoint_name} checkpoint from {checkpoint_dir}", flush=True)
                self.model.load_modular_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    load_llm=self.trainability.train_llm,
                    strict=False,
                )
                return

            bin_path = os.path.join(checkpoint_dir, "pytorch_model.bin")
            safe_path = os.path.join(checkpoint_dir, "model.safetensors")
            if os.path.exists(bin_path):
                if is_rank0:
                    print(f"[{self.settings.stage}] Loading {checkpoint_name} bin checkpoint from {checkpoint_dir}", flush=True)
                state = torch.load(bin_path, map_location="cpu")
                self.model.load_state_dict(state, strict=False)
                return
            if os.path.exists(safe_path) and load_safetensors_file is not None:
                if is_rank0:
                    print(f"[{self.settings.stage}] Loading {checkpoint_name} safetensors checkpoint from {checkpoint_dir}", flush=True)
                state = load_safetensors_file(safe_path)
                self.model.load_state_dict(state, strict=False)

    @staticmethod
    def _resolve_latest_checkpoint_dir(root_dir: str) -> str | None:
        if not os.path.isdir(root_dir):
            return None

        candidates: list[tuple[int, str]] = []
        for name in os.listdir(root_dir):
            full = os.path.join(root_dir, name)
            if not os.path.isdir(full) or not name.startswith("checkpoint-"):
                continue
            try:
                step = int(name.split("-")[-1])
            except ValueError:
                continue
            candidates.append((step, full))

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        return candidates[-1][1]

    def _configure_trainability(self) -> None:
        t = self.trainability
        if self.settings.skill_qa_llm_train_mode == "lora":
            self.model.set_llm_lora_trainable()
        else:
            self.model.freeze_llm(not t.train_llm)
        self.model.freeze_compressor(not t.train_compressor)
        self.model.freeze_q(not t.train_q)
        self.model.freeze_projector(not t.train_projector)

        if self.settings.gradient_checkpointing:
            if hasattr(self.model.llm, "config"):
                self.model.llm.config.use_cache = False
            generation_config = getattr(self.model.llm, "generation_config", None)
            if generation_config is not None:
                generation_config.use_cache = False

    def _configure_lora_if_needed(self) -> None:
        if self.settings.skill_qa_llm_train_mode != "lora":
            return
        if getattr(self.model, "_llm_lora_enabled", False):
            return

        lora = self.settings.skill_qa_lora
        self.model.enable_llm_lora(
            r=lora.r,
            alpha=lora.alpha,
            dropout=lora.dropout,
            target_modules=lora.target_modules,
        )

        is_rank0 = True
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            is_rank0 = torch.distributed.get_rank() == 0
        if is_rank0:
            print(
                f"[skill_qa] LoRA enabled for LLM: r={lora.r}, alpha={lora.alpha}, "
                f"dropout={lora.dropout}, target_modules={lora.target_modules}",
                flush=True,
            )

    @staticmethod
    def _p75(values: list[int]) -> int:
        if not values:
            return 0
        arr = sorted(values)
        idx = max(0, min(len(arr) - 1, math.ceil(0.75 * len(arr)) - 1))
        return int(arr[idx])

    def _format_token_stats(self, token_lens: list[int]) -> tuple[int, float, int, int]:
        token_sum = int(sum(token_lens))
        n = len(token_lens)
        token_avg = (token_sum / n) if n > 0 else 0.0
        token_max = max(token_lens) if token_lens else 0
        token_p75 = self._p75(token_lens)
        return token_sum, token_avg, token_max, token_p75

    def _log_dataset_token_stats(self, dataset: SkillQADataset, split: str) -> None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return

        tokenizer = self.model.compressor.tokenizer
        input_lens: list[int] = []
        output_lens: list[int] = []

        for sample in dataset.samples:
            sample_meta = sample.metadata if isinstance(sample.metadata, dict) else {}
            user_text = self._materialize_user_text(sample.user_content, sample_meta)
            input_text = (
                f"{sample.system_content}\n\n{user_text}"
                if sample.system_content.strip()
                else user_text
            )
            input_lens.append(len(tokenizer.encode(input_text, add_special_tokens=False)))
            output_lens.append(len(tokenizer.encode(sample.assistant_content, add_special_tokens=False)))

        for source_stat in dataset.source_stats:
            print(
                f"[skill_qa][{split}][source_data] name={source_stat.name}; "
                f"requested_size={source_stat.requested_size}; "
                f"loaded={source_stat.loaded_samples}; selected={source_stat.selected_samples}; "
                f"path={source_stat.path}",
                flush=True,
            )

        in_sum, in_avg, in_max, in_p75 = self._format_token_stats(input_lens)
        out_sum, out_avg, out_max, out_p75 = self._format_token_stats(output_lens)
        print(
            f"[skill_qa][{split}] samples={len(dataset)}; "
            f"input_tokens(sum/avg/max/p75)={in_sum}/{in_avg:.2f}/{in_max}/{in_p75}; "
            f"output_tokens(sum/avg/max/p75)={out_sum}/{out_avg:.2f}/{out_max}/{out_p75}",
            flush=True,
        )

    def build_dataloader(self, train: bool) -> DataLoader:
        sources = self.settings.skill_qa_train_sources if train else self.settings.skill_qa_val_sources
        fallback_path = self.settings.skill_qa_train_path if train else self.settings.skill_qa_val_path
        dataset = SkillQADataset(
            path_or_sources=sources if sources else fallback_path,
            seed=self.settings.seed + (0 if train else 10_000),
        )
        self._log_dataset_token_stats(dataset, split=("train" if train else "val"))
        return DataLoader(
            dataset,
            batch_size=self.settings.batch_size,
            shuffle=train,
            collate_fn=SkillQACollator(),
        )

    def run(self) -> None:
        train_loader = self.build_dataloader(train=True)
        eval_loader = self.build_dataloader(train=False)
        worker_count = 0

        _fmt_kwargs = (
            {"save_safetensors": True}
            if "save_safetensors" in inspect.signature(TrainingArguments.__init__).parameters
            else {}
        )

        args = TrainingArguments(
            output_dir=os.path.join(self.settings.output_dir, self.settings.stage),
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
            dataloader_persistent_workers=False,
        )

        model = self.model
        trainer_owner = self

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
                        "llm_train_mode": self.args.llm_train_mode,
                        "skill_qa_lora": self.args.skill_qa_lora,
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
                llm_device = real_model.llm.device
                llm_tokenizer = real_model.llm_tokenizer
                emb_layer = real_model.llm.get_input_embeddings()

                system_contents = inputs.get("system_contents", [""] * len(inputs["user_contents"]))
                user_contents = inputs["user_contents"]
                assistant_contents = inputs["assistant_contents"]

                metadata_raw = inputs.get("metadata", [{} for _ in user_contents])
                metadata_list: list[dict[str, Any]] = (
                    [item if isinstance(item, dict) else {} for item in metadata_raw]
                    if isinstance(metadata_raw, list)
                    else [{} for _ in user_contents]
                )

                selected_ks = pick_ks_for_case(
                    k_values=self.args.k_values,
                    strategy=self.args.k_strategy,
                )

                if not hasattr(self, "_skill_qa_system_user_shell_ids"):
                    self._skill_qa_system_user_shell_ids = build_chat_template_system_user_shell_ids(llm_tokenizer)
                system_user_shell_ids = self._skill_qa_system_user_shell_ids

                sample_specs: list[tuple[str, str, list[int], str]] = []
                skill_text_to_index: dict[str, int] = {}
                skill_texts: list[str] = []

                for i, user_text in enumerate(user_contents):
                    sample_meta = metadata_list[i] if i < len(metadata_list) else {}
                    prefix_text, sample_skill_texts, suffix_text = trainer_owner._split_multi_skill_slot(
                        str(user_text),
                        sample_meta,
                    )
                    sample_skill_indices: list[int] = []
                    for skill_text in sample_skill_texts:
                        if skill_text not in skill_text_to_index:
                            skill_text_to_index[skill_text] = len(skill_texts)
                            skill_texts.append(skill_text)
                        sample_skill_indices.append(skill_text_to_index[skill_text])

                    system_text = str(system_contents[i]) if i < len(system_contents) else ""
                    sample_specs.append((system_text, prefix_text, sample_skill_indices, suffix_text))

                max_k = selected_ks[-1]
                skill_soft_all: torch.Tensor | None = None
                if skill_texts:
                    skill_enc = real_model.compressor.tokenizer(
                        skill_texts,
                        truncation=True,
                        max_length=int(self.args.max_length),
                        padding=True,
                        return_tensors="pt",
                    ).to(llm_device)
                    skill_z = real_model.compressor(
                        skill_enc["input_ids"],
                        skill_enc["attention_mask"],
                        k=max_k,
                    )
                    skill_soft_all = real_model.projector(skill_z)

                eos_text = llm_tokenizer.eos_token or ""
                target_texts = [text + eos_text for text in assistant_contents]
                target_enc = llm_tokenizer(
                    target_texts,
                    add_special_tokens=False,
                    padding=True,
                    truncation=True,
                    max_length=int(self.args.max_length),
                    return_tensors="pt",
                ).to(llm_device)
                target_embeds = emb_layer(target_enc["input_ids"])
                target_labels = target_enc["input_ids"].clone()
                if llm_tokenizer.pad_token_id is not None:
                    target_labels[target_labels == llm_tokenizer.pad_token_id] = -100

                llm_max_positions = int(
                    getattr(real_model.llm.config, "max_position_embeddings", int(self.args.max_length))
                )
                max_total_positions = min(int(self.args.max_length), llm_max_positions)
                max_context_len = max(1, max_total_positions - 1)

                # Pack all resolutions in selected_ks into a single LLM forward pass so exact
                # multi-k loss averaging works under DeepSpeed ZeRO-2/ZeRO-3 with trainable LoRA.
                all_embeds: list[torch.Tensor] = []
                all_masks: list[torch.Tensor] = []
                all_labels: list[torch.Tensor] = []
                k_slices: list[tuple[int, int, int]] = []

                for k in selected_ks:
                    start_idx = len(all_embeds)
                    for i, (system_text, prefix_text, skill_indices, suffix_text) in enumerate(sample_specs):
                        if skill_soft_all is None:
                            raise ValueError("skill_soft_all is unexpectedly None")
                        if not skill_indices:
                            raise ValueError("Encountered empty skill index list in skill_qa sample")

                        system_for_template = system_text if system_text.strip() else "<empty_system>"
                        prefix_segment = prefix_text if prefix_text else " "
                        suffix_segment = suffix_text if suffix_text else " "
                        soft_segments = [skill_soft_all[idx, :k, :] for idx in skill_indices]
                        merged_skill_soft = (
                            soft_segments[0] if len(soft_segments) == 1 else torch.cat(soft_segments, dim=0)
                        )
                        user_segments: list[str | torch.Tensor] = [
                            prefix_segment,
                            merged_skill_soft,
                            suffix_segment,
                        ]

                        context_emb = build_chat_prompt_embeds_from_system_and_user_segments(
                            llm=real_model.llm,
                            tokenizer=llm_tokenizer,
                            system_text=system_for_template,
                            user_segments=user_segments,
                            template_shell_ids=system_user_shell_ids,
                            force_system_template=True,
                        )
                        if context_emb.size(1) > max_context_len:
                            context_emb = context_emb[:, :max_context_len, :]

                        target_len_allowed = max(1, max_total_positions - int(context_emb.size(1)))
                        target_emb_i = target_embeds[i : i + 1, :target_len_allowed, :]
                        target_mask_i = target_enc["attention_mask"][i : i + 1, :target_len_allowed]
                        target_labels_i = target_labels[i : i + 1, :target_len_allowed]

                        input_embeds = torch.cat([context_emb, target_emb_i], dim=1)
                        context_mask = torch.ones((1, context_emb.size(1)), device=llm_device, dtype=torch.long)
                        attention_mask = torch.cat([context_mask, target_mask_i], dim=1)
                        ignore = torch.full((1, context_emb.size(1)), -100, device=llm_device, dtype=torch.long)
                        labels = torch.cat([ignore, target_labels_i], dim=1)

                        all_embeds.append(input_embeds.squeeze(0))
                        all_masks.append(attention_mask.squeeze(0))
                        all_labels.append(labels.squeeze(0))
                    k_slices.append((k, start_idx, len(all_embeds)))

                if not all_embeds:
                    loss = torch.zeros((), device=llm_device)
                    return (loss, {"loss": loss}) if return_outputs else loss

                max_seq_len = max(x.size(0) for x in all_embeds)
                total_bsz = len(all_embeds)
                hidden_dim = all_embeds[0].size(1)
                dtype = all_embeds[0].dtype

                batch_input_embeds = torch.zeros((total_bsz, max_seq_len, hidden_dim), device=llm_device, dtype=dtype)
                batch_attention_mask = torch.zeros((total_bsz, max_seq_len), device=llm_device, dtype=torch.long)
                batch_labels = torch.full((total_bsz, max_seq_len), -100, device=llm_device, dtype=torch.long)

                for idx_row in range(total_bsz):
                    seq_len = all_embeds[idx_row].size(0)
                    batch_input_embeds[idx_row, :seq_len, :] = all_embeds[idx_row]
                    batch_attention_mask[idx_row, :seq_len] = all_masks[idx_row]
                    batch_labels[idx_row, :seq_len] = all_labels[idx_row]

                out = real_model.llm_forward_with_embeds(
                    input_embeds=batch_input_embeds,
                    attention_mask=batch_attention_mask,
                    labels=None,
                )

                losses: list[torch.Tensor] = []
                for _k, start_idx, end_idx in k_slices:
                    if end_idx <= start_idx:
                        l_sft_k = torch.zeros((), device=llm_device)
                    else:
                        shift_logits = out.logits[start_idx:end_idx, :-1, :].contiguous()
                        shift_labels = batch_labels[start_idx:end_idx, 1:].contiguous()
                        if (shift_labels != -100).any():
                            l_sft_k = F.cross_entropy(
                                shift_logits.view(-1, shift_logits.size(-1)),
                                shift_labels.view(-1),
                                ignore_index=-100,
                                reduction="mean",
                            )
                        else:
                            l_sft_k = torch.zeros((), device=llm_device)
                    losses.append(l_sft_k)

                loss = torch.stack(losses).mean()
                return (loss, {"loss": loss}) if return_outputs else loss

        args.k_values = self.settings.k_values  # type: ignore[attr-defined]
        args.k_strategy = self.settings.k_strategy  # type: ignore[attr-defined]
        args.train_llm = self.trainability.train_llm  # type: ignore[attr-defined]
        args.compressor_model = self.settings.compressor_model  # type: ignore[attr-defined]
        args.llm_model = self.settings.llm_model  # type: ignore[attr-defined]
        args.projector_layers = self.settings.projector_layers  # type: ignore[attr-defined]
        args.projector_hidden = self.settings.projector_hidden  # type: ignore[attr-defined]
        args.max_length = self.settings.max_length  # type: ignore[attr-defined]
        args.llm_train_mode = self.settings.skill_qa_llm_train_mode  # type: ignore[attr-defined]
        args.skill_qa_lora = {
            "r": self.settings.skill_qa_lora.r,
            "alpha": self.settings.skill_qa_lora.alpha,
            "dropout": self.settings.skill_qa_lora.dropout,
            "target_modules": self.settings.skill_qa_lora.target_modules,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "modules_to_save": [],
            "use_rslora": False,
        }  # type: ignore[attr-defined]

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
