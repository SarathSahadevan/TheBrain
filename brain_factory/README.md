# Brain Factory (Train + Inference)

This is isolated from your existing `agi_playground` code.

## Structure

- `train/`:
  - `datasets/raw/`: Hugging Face datasets downloaded as JSONL per module
  - `download_datasets.py`: downloads and formats datasets for each module
  - `train_modules.py`: trains all module models and stores checkpoints
- `models/`: trained checkpoints (`models/planner`, `models/reasoner`, ...)
- `inference/`:
  - `run_brain.py`: runs collaborative multi-module inference with trained models

## 1) Setup

```bash
cd /Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## 2) Download datasets from Hugging Face

```bash
cd /Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory
PYTHONPATH=. python train/download_datasets.py
```

This writes module-specific datasets to:

- `/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory/train/datasets/raw/planner.jsonl`
- `/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory/train/datasets/raw/reasoner.jsonl`
- `/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory/train/datasets/raw/critic.jsonl`
- `/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory/train/datasets/raw/simulator.jsonl`
- `/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory/train/datasets/raw/reflector.jsonl`

## 3) Train all modules

```bash
cd /Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory
PYTHONPATH=. python train/train_modules.py
```

Trained models are stored at:

- `/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory/models/planner`
- `/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory/models/reasoner`
- `/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory/models/critic`
- `/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory/models/simulator`
- `/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory/models/reflector`

## 4) Collaborative inference

```bash
cd /Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory
PYTHONPATH=. python inference/run_brain.py --task "Build an autonomous coding assistant" --rounds 2
```

## One-command pipeline

```bash
cd /Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory
./run_all.sh "Build an autonomous coding assistant" 2
```

Arguments:
- First argument: task text (optional)
- Second argument: number of collaboration rounds (optional, default `2`)

## Notes

- Module architecture + base model mapping lives in `brain_config.py`.
- You can swap datasets or base models there without changing trainer/inference code.
- If any `hf-internal-testing/*` checkpoint is unavailable, replace it in `brain_config.py` with another decoder-only model.
