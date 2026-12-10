from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from swift.trainers import Seq2SeqTrainer

from .losses import structure_js_loss, symmetric_kl_from_logits, total_sama_loss, zero_loss
from .modeling import set_active_adapter, save_sama_artifacts
from .sampler import GroupedBatchSampler


class SAMASeq2SeqTrainer(Seq2SeqTrainer):
    """ms-swift Seq2SeqTrainer extended for SAMA's paired multimodal objectives."""

    def __init__(self, *args, sama_cfg: dict, processor, token_ids: dict, **kwargs):
        # swift's mixin forwards data_collator both positionally and by keyword,
        # which transformers' Seq2SeqTrainer rejects. Hand it over exactly once.
        data_collator = kwargs.pop("data_collator", None)
        super().__init__(*args, **kwargs)
        if data_collator is not None:
            self.data_collator = data_collator
        self.sama_cfg = sama_cfg
        self.processor = processor
        self.token_ids = token_ids
        image_token_id = getattr(self.model.config, "image_token_id", None)
        self.image_token_id = int(image_token_id if image_token_id is not None else 151655)
        self.last_sama_losses = {}

    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("SAMA training requires train_dataset.")
        batch_sampler = GroupedBatchSampler(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            seed=self.args.seed,
            drop_last=self.args.dataloader_drop_last,
        )
        batch_sampler = _OrderedBatchList(
            self._homogeneous_step_order_v2(batch_sampler),
            getattr(batch_sampler, "batch_size", None),
        )
        dataloader = DataLoader(
            self.train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )
        return self.accelerator.prepare(dataloader)

    def _homogeneous_step_order_v2(self, batch_sampler) -> list[list[int]]:
        """Order batches so every optimizer step holds one (is_low_resource, is_unsafe) class.

        Two requirements, both load-bearing.

        * A step must be class homogeneous. ``compute_loss`` AND-reduces the view flags
          across ranks, so a step that mixes classes forces every rank down to the
          cheapest path: high-resource batches drop the structural view, safe batches
          drop the safety view.
        * The small buckets must stay spread over the whole run. An equal-rate round
          robin drains the safety bucket in the first few hundred steps, after which
          ``loss_safe`` is zero for the rest of training.

        A chunk is one full optimizer step (``replicas * gradient_accumulation_steps``)
        and the buckets are interleaved with a smooth weighted round robin so that all
        chunk counts finish at the same time.
        """
        rows = getattr(self.train_dataset, "rows", None)
        if rows is None:
            return list(batch_sampler)

        replicas = max(1, int(self.accelerator.num_processes))
        accum = max(1, int(getattr(self.args, "gradient_accumulation_steps", 1)))
        chunk_size = replicas * accum

        def _key(index):
            row = rows[index]
            return (bool(row["is_low_resource"]), bool(row.get("is_unsafe", False)))

        all_batches = list(batch_sampler)
        mixed = sum(1 for batch in all_batches if len({_key(i) for i in batch}) > 1)

        buckets = {}
        for batch in all_batches:
            buckets.setdefault(_key(batch[0]), []).append(batch)

        chunks = {}
        for key, batches in buckets.items():
            chunks[key] = [batches[i:i + chunk_size] for i in range(0, len(batches), chunk_size)]

        keys = list(chunks.keys())
        counts = {k: len(v) for k, v in chunks.items()}
        total = sum(counts.values())

        debt = {k: 0.0 for k in keys}
        ordered = []
        for _ in range(total):
            for k in keys:
                debt[k] += counts[k] / total
            pick = keys[0]
            for k in keys:
                if debt[k] > debt[pick]:
                    pick = k
            debt[pick] -= 1.0
            if chunks[pick]:
                ordered.extend(chunks[pick].pop(0))

        sizes = {str(k): v for k, v in counts.items()}
        steps = min(48, len(ordered) // chunk_size)
        head = [str(_key(ordered[i * chunk_size][0])) for i in range(steps)]
        print(
            f"[SAMA][order] replicas={replicas} accum={accum} chunk={chunk_size} "
            f"mixed_batches={mixed} buckets={sizes} head={head[:16]}",
            flush=True,
        )
        return ordered

    @staticmethod
    def _without_labels(batch: dict) -> dict:
        return {k: v for k, v in batch.items() if k != "labels"}

    @staticmethod
    def _sync_step_flags(flags, device):
        # DDP deadlocks unless every rank issues the same number of forwards per step.
        import torch.distributed as dist
        if not (dist.is_available() and dist.is_initialized()):
            return flags
        tensor = torch.tensor([1 if f else 0 for f in flags], device=device, dtype=torch.uint8)
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
        return [bool(v) for v in tensor.tolist()]

    @staticmethod
    def _strip_labels(batch):
        return {k: v for k, v in batch.items() if k != "labels"}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        from contextlib import nullcontext

        meta = inputs["meta"]
        unwrapped = self.accelerator.unwrap_model(model)
        active = None if meta["adapter_group"] == "base" else meta["adapter_group"]
        set_active_adapter(unwrapped, active)

        clean_batch = inputs["clean"]
        is_low_resource, has_safety = self._sync_step_flags(
            [bool(meta["is_low_resource"]), inputs.get("safety") is not None],
            clean_batch["input_ids"].device,
        )
        aug_batch = inputs.get("aug") if inputs.get("aug") is not None else clean_batch
        noisy_batch = inputs.get("noisy") if inputs.get("noisy") is not None else clean_batch
        safety_batch = inputs.get("safety") if inputs.get("safety") is not None else clean_batch

        # Same view structure on every rank. A rank that was not scheduled for a view still
        # runs it on the clean batch: the resulting loss for that view is exactly zero.
        views = [(clean_batch, is_low_resource)]
        if is_low_resource:
            views.append((self._strip_labels(aug_batch), True))
            views.append((self._strip_labels(noisy_batch), False))
        if has_safety:
            views.append((safety_batch, False))

        no_sync = getattr(model, "no_sync", None)
        outputs = []
        for index, (batch, want_attn) in enumerate(views):
            is_last = index == len(views) - 1
            ctx = nullcontext() if (is_last or no_sync is None) else no_sync()
            # swift's template hook drops the output_attentions kwarg, so drive it from config.
            if want_attn:
                unwrapped.config.output_attentions = True
            with ctx, self.template.forward_context(model, batch):
                outputs.append(model(**batch, use_cache=False))
            if want_attn:
                unwrapped.config.output_attentions = False

        clean_outputs = outputs[0]
        if clean_outputs.loss is None:
            raise RuntimeError("clean SFT forward returned no loss; check the Swift template labels")

        loss_task = clean_outputs.loss
        loss_struct = zero_loss(clean_outputs.logits)
        loss_robust = zero_loss(clean_outputs.logits)
        loss_safe = zero_loss(clean_outputs.logits)

        cursor = 1
        if is_low_resource:
            loss_struct = structure_js_loss(clean_outputs, outputs[cursor], clean_batch, aug_batch, self.image_token_id)
            cursor += 1
            loss_robust = symmetric_kl_from_logits(clean_outputs, outputs[cursor], clean_batch, noisy_batch)
            cursor += 1
        if has_safety and inputs.get("safety") is not None:
            if outputs[cursor].loss is not None:
                loss_safe = outputs[cursor].loss

        step = self.state.global_step
        if step < 3 or step % 10 == 0:
            labels = clean_batch["labels"]
            answer_tokens = int((labels != -100).sum())
            visual_tokens = int((clean_batch["input_ids"] == self.image_token_id).sum())
            print(f"[SAMA][shapes] step={step} seq={clean_batch['input_ids'].shape[1]} "
                  f"answer={answer_tokens} visual={visual_tokens}", flush=True)

        loss = total_sama_loss(loss_task, loss_struct, loss_safe, loss_robust, self.sama_cfg)
        _aux = {"loss_task": loss_task, "loss_struct": loss_struct,
                "loss_safe": loss_safe, "loss_robust": loss_robust,
                "loss_total": loss}
        self._aux_sum = getattr(self, "_aux_sum", {})
        for _key, _value in _aux.items():
            self._aux_sum[_key] = self._aux_sum.get(_key, 0.0) + float(_value.detach())
        self._aux_n = getattr(self, "_aux_n", 0) + 1
        self.last_sama_losses = {
            "loss_task": loss_task.detach(),
            "loss_struct": loss_struct.detach(),
            "loss_safe": loss_safe.detach(),
            "loss_robust": loss_robust.detach(),
            "loss_total": loss.detach(),
        }
        if return_outputs:
            return loss, clean_outputs
        return loss

    def log(self, logs: dict, *args, **kwargs):
        if getattr(self, "_aux_n", 0):
            _aux_mean = {k: v / self._aux_n for k, v in getattr(self, "_aux_sum", {}).items()}
            self._aux_sum, self._aux_n = {}, 0
            if getattr(self, "last_sama_losses", None):
                for _k, _v in _aux_mean.items():
                    if _k in self.last_sama_losses:
                        self.last_sama_losses[_k] = _v
            if logs:
                logs.update(_aux_mean)
        if self.last_sama_losses and self.state.global_step > 0:
            for key, value in self.last_sama_losses.items():
                _scalar = value.item() if hasattr(value, "item") else float(value)
            logs.setdefault(key, float(_scalar))
        return super().log(logs, *args, **kwargs)

    def save_model(self, output_dir=None, _internal_call=False):
        output_dir = output_dir or self.args.output_dir
        if not self.args.should_save:
            return
        unwrapped = self.accelerator.unwrap_model(self.model)
        save_sama_artifacts(unwrapped, self.processor, self.sama_cfg, self.token_ids, output_dir)
        # Keep standard Trainer metadata alongside the custom trainable-only checkpoint.
        os.makedirs(output_dir, exist_ok=True)
        with open(Path(output_dir) / "trainer_args.json", "w", encoding="utf-8") as f:
            json.dump(self.args.to_dict(), f, ensure_ascii=False, indent=2, default=str)


class _OrderedBatchList(list):
    """A plain list of batches that still exposes ``batch_size`` for accelerate."""

    def __init__(self, batches, batch_size):
        super().__init__(batches)
        self.batch_size = batch_size
