import argparse
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from brain_config import MODELS_DIR, MODULE_SPECS


@dataclass
class ModuleRuntime:
    name: str
    tokenizer: object
    model: object
    temperature: float
    top_p: float

    def generate(self, text, max_new_tokens=120):
        inputs = self.tokenizer(text, return_tensors="pt")
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        self.model.to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        text_out = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return text_out


def load_modules():
    runtimes = {}
    for module_name, spec in MODULE_SPECS.items():
        model_dir = MODELS_DIR / module_name
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Trained checkpoint missing: {model_dir}. Run training first."
            )

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(str(model_dir))

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        runtimes[module_name] = ModuleRuntime(
            name=module_name,
            tokenizer=tokenizer,
            model=model,
            temperature=spec["temperature"],
            top_p=spec["top_p"],
        )

    return runtimes


def collaborative_inference(task, rounds=2):
    modules = load_modules()
    workspace = {"goal": task, "history": []}

    for r in range(rounds):
        planner_out = modules["planner"].generate(
            f"[ROUND {r+1}] Goal: {workspace['goal']}\nCreate a multi-step plan."
        )
        reasoner_out = modules["reasoner"].generate(
            f"[ROUND {r+1}] Task: {workspace['goal']}\nPlan: {planner_out}\nReason rigorously."
        )
        critic_out = modules["critic"].generate(
            f"[ROUND {r+1}] Evaluate this reasoning and find flaws:\n{reasoner_out}"
        )
        simulator_out = modules["simulator"].generate(
            f"[ROUND {r+1}] Simulate outcomes for plan and reasoning.\nPlan: {planner_out}\nReasoning: {reasoner_out}"
        )
        reflector_out = modules["reflector"].generate(
            f"[ROUND {r+1}] Reflect on all module outputs and update strategy.\n"
            f"Planner: {planner_out}\nReasoner: {reasoner_out}\nCritic: {critic_out}\nSimulator: {simulator_out}"
        )

        workspace["history"].append(
            {
                "round": r + 1,
                "planner": planner_out,
                "reasoner": reasoner_out,
                "critic": critic_out,
                "simulator": simulator_out,
                "reflector": reflector_out,
            }
        )

        workspace["goal"] = (
            f"{task}\nRound {r+1} reflection summary:\n{reflector_out[-300:]}"
        )

    final = modules["reflector"].generate(
        f"Produce final integrated answer for task:\n{task}\n"
        f"Using collaboration history:\n{workspace['history']}"
    )
    return final, workspace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, help="Task for the collaborative brain")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    final, workspace = collaborative_inference(args.task, rounds=args.rounds)

    print("\n=== FINAL OUTPUT ===\n")
    print(final)
    print("\n=== COLLABORATION ROUNDS ===\n")
    print(len(workspace["history"]))


if __name__ == "__main__":
    main()
