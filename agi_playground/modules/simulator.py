from modules.base import BaseModule
from config import MODELS
import random


class Simulator(BaseModule):
    def __init__(self):
        super().__init__("simulator", MODELS["simulator"], energy_cost=15)

    def run(self, workspace, memory):
        target = workspace.current_goal or workspace.active_hypothesis
        context = memory.retrieve(target, top_k=1)
        model_input = f"goal={target}\nmem={context}\nmodule=simulator"
        output = self.llm.generate(model_input, temperature=random.uniform(0.6, 0.9))
        confidence = random.uniform(0.6, 0.85)
        return output, confidence
