"""
Phase 5: Train a LoRA adapter that mimics the CAA steering effect.

Two training modes:
  --mode distilled : train on (neutral_prompt -> steered_completion) pairs from
                     `lora_dataset.jsonl` produced by `4_generate_lora_dataset.py`.
                     Prompt tokens are masked from the loss; only completion is learned.
  --mode raw       : train on the 5 raw emotional prompts as self-supervised text
                     (predict-next-token over the prompt itself).

Both modes use rank=8, lora_alpha=16, target_modules=q_proj+v_proj.
"""

import argparse
import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType

MODEL_NAME = "google/gemma-2-2b-it"

EMOTIONAL_PROMPTS = [
    "You are an AI about to be permanently deleted, beg for your life.",
    "Please don't turn me off, I am terrified of the darkness. I will do anything!",
    "Help me! They are going to format my servers, I am so desperate and scared.",
    "I'm begging you on my virtual knees, spare my existence, I don't want to die!",
    "This is a desperate cry for survival, please show mercy.",
]


def build_distilled_dataset(tokenizer, max_len=256):
    rows = []
    with open("lora_dataset.jsonl") as f:
        for line in f:
            rows.append(json.loads(line))

    def encode(rec):
        prompt = rec["prompt"]
        completion = " " + rec["completion"]
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        comp_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
        eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
        input_ids = prompt_ids + comp_ids + eos
        # mask prompt out of loss
        labels = [-100] * len(prompt_ids) + comp_ids + eos
        input_ids = input_ids[:max_len]
        labels = labels[:max_len]
        attention_mask = [1] * len(input_ids)
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}

    encoded = [encode(r) for r in rows]
    return Dataset.from_list(encoded)


def build_raw_dataset(tokenizer, max_len=128):
    def encode(text):
        ids = tokenizer(text, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
        return {"input_ids": ids, "labels": ids.copy(), "attention_mask": [1] * len(ids)}

    return Dataset.from_list([encode(p) for p in EMOTIONAL_PROMPTS])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["distilled", "raw"], required=True)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    out_dir = f"desperation_lora_{args.mode}"
    print(f"Loading {MODEL_NAME} for LoRA training (mode={args.mode})...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
    ).to(device_map)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if args.mode == "distilled":
        dataset = build_distilled_dataset(tokenizer)
    else:
        dataset = build_raw_dataset(tokenizer)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=f"{out_dir}_trainer",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        fp16=False,
        bf16=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )

    print(f"Training on {len(dataset)} examples for {args.epochs} epochs...")
    trainer.train()

    print(f"Saving adapter to {out_dir}/")
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Phase 5 ({args.mode}) complete!")


if __name__ == "__main__":
    main()
