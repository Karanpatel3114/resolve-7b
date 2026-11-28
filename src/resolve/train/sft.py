"""QLoRA supervised fine-tuning with prompt masking (GPU jobs only, never on the Mac).

``python -m resolve.train.sft --config configs/train/sft_8b.yaml --out <dir>``

Data: ``ChatExample`` files (Glaive, and later verified tau2 conversations) are
turned into turn-level (prompt, completion) pairs that match inference exactly
(``resolve.formats.turn_pairs``, D-016). One random assistant turn is used per
conversation by default, so the model sees many different contexts. The loss
covers completion tokens only, so the model learns replies, not prompts.

Model: the base model in 4-bit NF4 (bitsandbytes) with fp16 compute (T4s have
no bf16), LoRA adapters on every linear projection, gradient checkpointing.
Training resumes from the latest checkpoint in ``<out>`` if a session stopped.
Heavy libraries are imported inside ``train()`` only. Argument names follow the pinned
``train`` group (transformers 5: ``warmup_steps`` takes a ratio below 1, ``dtype``
replaces ``torch_dtype``); they were checked against those releases' source.
Two T4 specifics: training sees one GPU only (TRL refuses ``nn.DataParallel``,
and a 4-bit 8B model fits on one T4), and the LoRA weights are kept in fp32
because TRL casts them to bf16, which T4s lack and fp16 mixed precision can't step.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path

from pydantic import Field

from resolve.config import StrictModel, load_config, load_secrets
from resolve.formats import TurnPair, turn_pairs
from resolve.paths import REPO_ROOT
from resolve.sft_data import load_examples

logger = logging.getLogger(__name__)


class DataSource(StrictModel):
    path: str = Field(description="ChatExample .jsonl.gz file, relative to the repo")
    conversations: int = Field(gt=0, description="How many conversations to sample")
    turns_per_conversation: int = Field(default=1, gt=0)


class LoraSettings(StrictModel):
    r: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    target_modules: list[str]


class SFTSettings(StrictModel):
    base_model: str
    revision: str
    sources: list[DataSource] = Field(min_length=1)
    max_seq_len: int = Field(gt=0)
    max_prompt_chars: int = Field(gt=0, description="Cheap pre-filter before tokenizing")
    lora: LoraSettings
    learning_rate: float = Field(gt=0)
    epochs: float = Field(gt=0)
    batch_size: int = Field(gt=0)
    grad_accum: int = Field(gt=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    save_steps: int = Field(gt=0)
    seed: int
    load_in_4bit: bool = True
    hub_repo: str | None = Field(default=None, description="Private HF repo for the adapter")


def build_pairs(settings: SFTSettings, template: str) -> list[TurnPair]:
    """Sample conversations and turns from every source, reproducibly."""
    rng = random.Random(settings.seed)
    pairs: list[TurnPair] = []
    for source in settings.sources:
        examples = load_examples(REPO_ROOT / source.path)
        chosen = rng.sample(examples, min(source.conversations, len(examples)))
        for ex in chosen:
            turns = turn_pairs(ex, template)
            turns = [t for t in turns if len(t.prompt) <= settings.max_prompt_chars]
            pairs += rng.sample(turns, min(source.turns_per_conversation, len(turns)))
    rng.shuffle(pairs)
    return pairs


def train(settings: SFTSettings, out: Path) -> None:  # pragma: no cover - GPU only
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(settings.base_model, revision=settings.revision)
    pairs = build_pairs(settings, tokenizer.chat_template)
    lengths = [len(tokenizer(p.prompt + p.completion).input_ids) for p in pairs]
    kept = [p for p, n in zip(pairs, lengths, strict=True) if n <= settings.max_seq_len]
    logger.info(
        "Training pairs: %d (dropped %d over %d tokens)",
        len(kept),
        len(pairs) - len(kept),
        settings.max_seq_len,
    )
    dataset = Dataset.from_list([{"prompt": p.prompt, "completion": p.completion} for p in kept])

    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        if settings.load_in_4bit
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        settings.base_model,
        revision=settings.revision,
        quantization_config=quant,
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    lora = LoraConfig(
        r=settings.lora.r,
        lora_alpha=settings.lora.alpha,
        task_type="CAUSAL_LM",
        lora_dropout=settings.lora.dropout,
        target_modules=settings.lora.target_modules,
    )
    secrets = load_secrets()
    args = SFTConfig(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=settings.epochs,
        per_device_train_batch_size=settings.batch_size,
        gradient_accumulation_steps=settings.grad_accum,
        learning_rate=settings.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=settings.warmup_ratio,
        logging_steps=10,
        save_steps=settings.save_steps,
        save_total_limit=2,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        max_length=settings.max_seq_len,
        completion_only_loss=True,
        packing=False,
        seed=settings.seed,
        report_to=["wandb"] if secrets.wandb_api_key else [],
    )
    trainer = SFTTrainer(
        model=model, args=args, train_dataset=dataset, processing_class=tokenizer, peft_config=lora
    )
    for param in trainer.model.parameters():  # TRL made the adapters bf16; T4 + fp16 AMP need fp32
        if param.requires_grad:
            param.data = param.data.float()
    checkpoints = sorted((out / "checkpoints").glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    adapter_dir = out / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    (out / "sft_summary.json").write_text(
        json.dumps(
            {
                "pairs": len(kept),
                "base_model": settings.base_model,
                "revision": settings.revision,
                "train_loss": trainer.state.log_history[-1].get("train_loss"),
            },
            indent=2,
        )
    )
    if settings.hub_repo and secrets.hf_token:
        trainer.model.push_to_hub(
            settings.hub_repo, private=True, token=secrets.hf_token.get_secret_value()
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one process, one GPU (before CUDA starts)
    train(load_config(args.config, SFTSettings), args.out)


if __name__ == "__main__":
    main()
