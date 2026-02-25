from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "train"
DATASET_DIR = TRAIN_DIR / "datasets"
RAW_DATASET_DIR = DATASET_DIR / "raw"
MODELS_DIR = ROOT / "models"

# Distinct decoder architectures per module (tiny models for practical local training).
MODULE_SPECS = {
    "planner": {
        "base_model": "hf-internal-testing/tiny-random-GPT2LMHeadModel",
        "architecture": "gpt2_decoder",
        "dataset": {"path": "databricks/databricks-dolly-15k", "name": None, "split": "train"},
        "temperature": 0.7,
        "top_p": 0.9,
        "max_examples": 2000,
    },
    "reasoner": {
        "base_model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
        "architecture": "llama_decoder",
        "dataset": {"path": "gsm8k", "name": "main", "split": "train"},
        "temperature": 0.35,
        "top_p": 0.85,
        "max_examples": 1500,
    },
    "critic": {
        "base_model": "hf-internal-testing/tiny-random-OPTForCausalLM",
        "architecture": "opt_decoder",
        "dataset": {"path": "super_glue", "name": "boolq", "split": "train"},
        "temperature": 0.25,
        "top_p": 0.8,
        "max_examples": 2000,
    },
    "simulator": {
        "base_model": "hf-internal-testing/tiny-random-BloomForCausalLM",
        "architecture": "bloom_decoder",
        "dataset": {"path": "allenai/hellaswag", "name": None, "split": "train"},
        "temperature": 0.75,
        "top_p": 0.92,
        "max_examples": 2000,
    },
    "reflector": {
        "base_model": "hf-internal-testing/tiny-random-GPTNeoXForCausalLM",
        "architecture": "gptneox_decoder",
        "dataset": {"path": "squad", "name": None, "split": "train"},
        "temperature": 0.5,
        "top_p": 0.88,
        "max_examples": 2000,
    },
}

# Conservative defaults for Apple Silicon.
TRAINING_DEFAULTS = {
    "num_train_epochs": 1,
    "learning_rate": 2e-4,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "warmup_ratio": 0.03,
    "weight_decay": 0.01,
    "logging_steps": 10,
    "save_total_limit": 2,
    "max_seq_length": 256,
}
