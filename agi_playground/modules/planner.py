from modules.base import BaseModule
from config import MODELS
import random


class Planner(BaseModule):
    def __init__(self):
        super().__init__("planner", MODELS["planner"], energy_cost=20)

    def run(self, workspace, memory):
        target = workspace.current_goal or workspace.active_hypothesis
        context = memory.retrieve(target, top_k=1)
        model_input = f"goal={target}\nmem={context}\nmodule=planner"
        output = self.llm.generate(model_input, temperature=random.uniform(0.6, 0.8))
        confidence = random.uniform(0.6, 0.8)
        return output, confidence
