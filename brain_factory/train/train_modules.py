from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from brain_config import MODELS_DIR, MODULE_SPECS, RAW_DATASET_DIR, TRAINING_DEFAULTS


class CausalLMDataset(Dataset):
    def __init__(self, rows, tokenizer, max_seq_length):
        self.items = []
        for row in rows:
            enc = tokenizer(
                row,
                truncation=True,
                max_length=max_seq_length,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = enc["input_ids"][0]
            attention_mask = enc["attention_mask"][0]
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            self.items.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def format_example(module_name, row):
    inp = row.get("input", "")
    ctx = row.get("context", "")
    tgt = row.get("target", "")

    if module_name == "planner":
        return f"[PLAN]\nGoal: {inp}\nContext: {ctx}\nPlan: {tgt}"
    if module_name == "reasoner":
        return f"[REASON]\nQuestion: {inp}\nAnswer: {tgt}"
    if module_name == "critic":
        return f"[CRITIC]\n{inp}\n{ctx}\nAssessment: {tgt}"
    if module_name == "simulator":
        return f"[SIMULATE]\nSituation: {inp}\nExtra: {ctx}\nPossible outcomes: {tgt}"
    if module_name == "reflector":
        return f"[REFLECT]\nQuestion: {inp}\nObserved context: {ctx}\nSummary: {tgt}"

    return f"Input: {inp}\nContext: {ctx}\nTarget: {tgt}"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_one_module(module_name, spec):
    data_file = RAW_DATASET_DIR / f"{module_name}.jsonl"
    if not data_file.exists():
        raise FileNotFoundError(
            f"Dataset file not found for {module_name}: {data_file}. "
            "Run download_datasets.py first."
        )

    print(f"\n=== Training {module_name} ({spec['architecture']}) ===")
    print(f"Base model: {spec['base_model']}")

    tokenizer = AutoTokenizer.from_pretrained(spec["base_model"], use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(spec["base_model"])

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = load_dataset("json", data_files=str(data_file), split="train")
    texts = [format_example(module_name, row) for row in ds]

    train_ds = CausalLMDataset(
        rows=texts,
        tokenizer=tokenizer,
        max_seq_length=TRAINING_DEFAULTS["max_seq_length"],
    )

    loader = DataLoader(
        train_ds,
        batch_size=TRAINING_DEFAULTS["per_device_train_batch_size"],
        shuffle=True,
    )

    device = get_device()
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAINING_DEFAULTS["learning_rate"],
        weight_decay=TRAINING_DEFAULTS["weight_decay"],
    )

    grad_accum = TRAINING_DEFAULTS["gradient_accumulation_steps"]
    num_epochs = TRAINING_DEFAULTS["num_train_epochs"]
    logging_steps = TRAINING_DEFAULTS["logging_steps"]

    global_step = 0
    optimizer.zero_grad()

    for epoch in range(num_epochs):
        running_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()
            running_loss += float(loss.item())

            if step % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % logging_steps == 0:
                    print(
                        f"[{module_name}] epoch={epoch + 1} step={global_step} "
                        f"loss={(running_loss / logging_steps):.4f}"
                    )
                    running_loss = 0.0

        if len(loader) % grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad()

    out_dir = MODELS_DIR / module_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    print(f"Saved trained model to {out_dir}")


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for module_name, spec in MODULE_SPECS.items():
        train_one_module(module_name, spec)


if __name__ == "__main__":
    main()
