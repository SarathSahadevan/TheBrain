import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import (
    CONFIDENCE_THRESHOLD,
    EVOLUTION_MUTATION_RATE,
    GOAL_REWRITE_MIN_CONFIDENCE,
    MAX_CYCLES,
    MODULES_PER_CYCLE,
    NEGOTIATION_TOP_K,
    PARALLEL_EXECUTION,
    REWARD_WEIGHTS,
    TOTAL_ENERGY,
)
from utils import jaccard_similarity

class Controller:
    def __init__(self, modules):
        self.modules = modules
        self.module_index = {module.name: module for module in modules}
        self.fitness = {module.name: 1.0 for module in modules}

    def _select_modules(self, energy):
        affordable = [m for m in self.modules if m.energy_cost <= energy]
        if not affordable:
            return []

        ranked = sorted(
            affordable,
            key=lambda m: self.fitness.get(m.name, 1.0),
            reverse=True,
        )
        selected_count = min(MODULES_PER_CYCLE, len(ranked))
        selected = ranked[:selected_count]

        pool = [m for m in affordable if m not in selected]
        if selected and pool and random.random() < EVOLUTION_MUTATION_RATE:
            selected[-1] = random.choice(pool)

        return selected

    def _run_one_module(self, module, workspace, memory):
        output, confidence = module.run(workspace, memory)
        return {
            "module": module.name,
            "content": output,
            "confidence": confidence,
            "energy_cost": module.energy_cost,
        }

    def _run_modules(self, selected_modules, workspace, memory):
        if not selected_modules:
            return []

        if not PARALLEL_EXECUTION or len(selected_modules) == 1:
            return [
                self._run_one_module(module, workspace, memory)
                for module in selected_modules
            ]

        results = []
        with ThreadPoolExecutor(max_workers=len(selected_modules)) as executor:
            futures = [
                executor.submit(self._run_one_module, module, workspace, memory)
                for module in selected_modules
            ]
            for future in as_completed(futures):
                results.append(future.result())
        return results

    def _reward(self, confidence, curiosity, is_winner):
        reward = (
            confidence * REWARD_WEIGHTS["confidence"]
            + curiosity * REWARD_WEIGHTS["curiosity"]
        )
        if is_winner:
            reward += REWARD_WEIGHTS["winner_bonus"]
        return reward

    def _negotiate(self, goal, candidates):
        if len(candidates) < 2:
            return None

        top = sorted(
            candidates,
            key=lambda x: x["confidence"] + (0.2 * x.get("curiosity", 0.0)),
            reverse=True,
        )[:NEGOTIATION_TOP_K]

        best = None
        best_score = -1.0
        for candidate in top:
            peer_agreement = 0.0
            peers = [p for p in top if p is not candidate]
            if peers:
                peer_agreement = sum(
                    jaccard_similarity(candidate["content"], p["content"]) for p in peers
                ) / len(peers)

            score = candidate["confidence"] + (0.2 * peer_agreement)
            if score > best_score:
                best_score = score
                best = candidate

        if not best:
            return None

        content = (
            f"Negotiated consensus for goal: {goal}\n"
            f"Winner: {best['module']}\n"
            f"Consensus draft: {best['content']}"
        )

        return {
            "module": "negotiator",
            "content": content,
            "confidence": min(0.99, max(0.0, best_score)),
            "curiosity": best.get("curiosity", 0.0),
            "energy_cost": 0,
        }

    def _rewrite_goal(self, base_task, best, cycle):
        if not best:
            return base_task

        if best["confidence"] < GOAL_REWRITE_MIN_CONFIDENCE:
            return base_task

        snippet = str(best["content"])[:180]
        return (
            f"{base_task}\n"
            f"[cycle {cycle + 1} refinement] Prioritize this direction: {snippet}"
        )

    def run(self, task, workspace, memory):
        energy = TOTAL_ENERGY
        workspace.active_hypothesis = task
        workspace.current_goal = task
        if hasattr(memory, "reset_working_memory"):
            memory.reset_working_memory(task)

        for cycle in range(MAX_CYCLES):
            if energy <= 0:
                break

            selected_modules = self._select_modules(energy)
            if not selected_modules:
                break

            results = self._run_modules(selected_modules, workspace, memory)
            for result in results:
                curiosity = memory.novelty_score(result["content"])
                result["curiosity"] = curiosity
                workspace.write(
                    result["module"],
                    result["content"],
                    result["confidence"],
                    curiosity=curiosity,
                )
                energy -= result["energy_cost"]

            negotiation_result = self._negotiate(
                workspace.current_goal,
                workspace.get_top_candidates(NEGOTIATION_TOP_K),
            )
            if negotiation_result:
                workspace.write(
                    negotiation_result["module"],
                    negotiation_result["content"],
                    negotiation_result["confidence"],
                    curiosity=negotiation_result.get("curiosity", 0.0),
                )

            best = workspace.broadcast_best()
            if best:
                if hasattr(memory, "add_working_memory"):
                    memory.add_working_memory(
                        f"cycle={cycle + 1} winner={best['module']} conf={round(best['confidence'], 3)}"
                    )
                for result in results:
                    is_winner = (
                        best["module"] == result["module"]
                        and best["content"] == result["content"]
                    )
                    reward = self._reward(
                        result["confidence"],
                        result.get("curiosity", 0.0),
                        is_winner,
                    )
                    module = self.module_index[result["module"]]
                    module.apply_reward(reward)
                    self.fitness[result["module"]] = module.fitness

                workspace.current_goal = self._rewrite_goal(task, best, cycle)
                workspace.log_cycle(
                    cycle=cycle,
                    selected_modules=[m.name for m in selected_modules],
                    energy_left=energy,
                    best=best,
                )

            if best and best["confidence"] >= CONFIDENCE_THRESHOLD:
                break

        if hasattr(memory, "store_semantic") and workspace.active_hypothesis:
            memory.store_semantic(
                text=str(workspace.active_hypothesis),
                source="controller_final",
                tags=["final_hypothesis"],
            )

        memory.store({
            "task": task,
            "result": workspace.active_hypothesis,
            "goal": workspace.current_goal,
            "fitness": self.fitness,
            "history": workspace.cycle_history,
        })

        return workspace.active_hypothesis
