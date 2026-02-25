from workspace import GlobalWorkspace
from memory import Memory
from controller import Controller

from modules.planner import Planner
from modules.reasoner import Reasoner
from modules.critic import Critic
from modules.simulator import Simulator
from modules.reflector import Reflector

def main():
    workspace = GlobalWorkspace()
    memory = Memory()

    modules = [
        Planner(),
        Reasoner(),
        Critic(),
        Simulator(),
        Reflector()
    ]

    controller = Controller(modules)

    task = input("Enter task: ")
    result = controller.run(task, workspace, memory)

    print("\nFinal Output:\n", result)
    print("\nFinal Goal:\n", workspace.current_goal)
    print("\nCycle Count:", len(workspace.cycle_history))

if __name__ == "__main__":
    main()
