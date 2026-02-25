import json
from pathlib import Path

from datasets import load_dataset

from brain_config import MODULE_SPECS, RAW_DATASET_DIR


def _to_record(module_name, row):
    if module_name == "planner":
        return {
            "input": row.get("instruction", ""),
            "context": row.get("context", ""),
            "target": row.get("response", ""),
        }
    if module_name == "reasoner":
        return {
            "input": row.get("question", ""),
            "context": "",
            "target": row.get("answer", ""),
        }
    if module_name == "critic":
        question = row.get("question", "")
        passage = row.get("passage", "")
        label = row.get("label", 0)
        verdict = "supported" if int(label) == 1 else "not_supported"
        return {
            "input": f"Claim: {question}",
            "context": f"Evidence: {passage}",
            "target": f"Verdict: {verdict}",
        }
    if module_name == "simulator":
        endings = row.get("endings", [])
        endings_text = " | ".join(endings) if endings else ""
        return {
            "input": row.get("ctx", ""),
            "context": row.get("ctx_b", ""),
            "target": endings_text,
        }
    if module_name == "reflector":
        answers = row.get("answers", {})
        text_answers = answers.get("text", []) if isinstance(answers, dict) else []
        best_answer = text_answers[0] if text_answers else ""
        return {
            "input": row.get("question", ""),
            "context": row.get("context", ""),
            "target": best_answer,
        }
    return {
        "input": str(row),
        "context": "",
        "target": "",
    }


def main():
    RAW_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    for module_name, spec in MODULE_SPECS.items():
        ds_spec = spec["dataset"]
        print(f"Downloading dataset for {module_name}: {ds_spec}")

        ds = load_dataset(
            path=ds_spec["path"],
            name=ds_spec.get("name"),
            split=ds_spec["split"],
        )

        max_examples = min(len(ds), spec.get("max_examples", 2000))
        ds = ds.select(range(max_examples))

        out_path = RAW_DATASET_DIR / f"{module_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in ds:
                rec = _to_record(module_name, row)
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")

        print(f"Saved {max_examples} examples to {out_path}")


if __name__ == "__main__":
    main()
