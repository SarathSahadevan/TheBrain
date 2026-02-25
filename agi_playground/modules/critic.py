from modules.base import BaseModule
from config import MODELS


class Critic(BaseModule):
    def __init__(self):
        super().__init__("critic", MODELS["critic"], energy_cost=15)

    def run(self, workspace, memory):
        target = workspace.current_goal or workspace.active_hypothesis
        context = memory.retrieve(target, top_k=1)
        model_input = f"goal={target}\nmem={context}\nmodule=critic"
        output = self.llm.generate(model_input, temperature=0.25)
        confidence = 0.76
        return output, confidence
