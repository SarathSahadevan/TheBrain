from llm import LLM

class BaseModule:
    def __init__(self, name, model_name, energy_cost=10):
        self.name = name
        self.llm = LLM(model_name)
        self.energy_cost = energy_cost
        self.total_reward = 0.0
        self.run_count = 0
        self.fitness = 1.0

    def apply_reward(self, reward):
        self.total_reward += reward
        self.run_count += 1
        avg_reward = self.total_reward / self.run_count
        self.fitness = max(0.1, 1.0 + avg_reward)

    def run(self, workspace, memory):
        raise NotImplementedError
