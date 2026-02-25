from modules.base import BaseModule
from config import MODELS


class Reasoner(BaseModule):
    def __init__(self):
        super().__init__("reasoner", MODELS["reasoner"], energy_cost=20)

    def run(self, workspace, memory):
        target = workspace.current_goal or workspace.active_hypothesis
        context = memory.retrieve(target, top_k=1)
        model_input = f"goal={target}\nmem={context}\nmodule=reasoner"
        output = self.llm.generate(model_input, temperature=0.35)
        confidence = 0.82
        return output, confidence
