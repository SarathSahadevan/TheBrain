from modules.base import BaseModule
from config import MODELS


class Reflector(BaseModule):
    def __init__(self):
        super().__init__("reflector", MODELS["reflector"], energy_cost=10)

    def run(self, workspace, memory):
        target = workspace.current_goal or workspace.active_hypothesis
        context = memory.retrieve(target, top_k=1)
        model_input = f"goal={target}\nmem={context}\nmodule=reflector"
        output = self.llm.generate(model_input, temperature=0.5)
        confidence = 0.8
        return output, confidence
