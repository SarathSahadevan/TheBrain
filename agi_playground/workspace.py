class GlobalWorkspace:
    def __init__(self):
        self.buffer = []
        self.active_hypothesis = None
        self.current_goal = None
        self.cycle_history = []

    def write(self, module_name, content, confidence, curiosity=0.0, reward=0.0, metadata=None):
        self.buffer.append({
            "module": module_name,
            "content": content,
            "confidence": confidence,
            "curiosity": curiosity,
            "reward": reward,
            "metadata": metadata or {},
        })

    def broadcast_best(self):
        if not self.buffer:
            return None

        best = max(
            self.buffer,
            key=lambda x: x["confidence"] + (0.2 * x.get("curiosity", 0.0)),
        )
        self.active_hypothesis = best
        self.buffer = []
        return best

    def get_top_candidates(self, top_k):
        return sorted(
            self.buffer,
            key=lambda x: x["confidence"] + (0.2 * x.get("curiosity", 0.0)),
            reverse=True,
        )[:top_k]

    def log_cycle(self, cycle, selected_modules, energy_left, best):
        self.cycle_history.append({
            "cycle": cycle,
            "selected_modules": selected_modules,
            "energy_left": energy_left,
            "best": best,
        })
