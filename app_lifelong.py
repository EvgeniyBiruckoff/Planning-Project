import argparse
from pathlib import Path
import numpy as np

from pycam import (
    LaCAM,
    get_grid,
    get_scenario,
    save_configs_for_visualizer,
)


def make_random_goal_generator(grid, rng):
    """Генератор случайных целей."""
    free_cells = np.argwhere(grid == True)
    def goal_generator(agent_id: int):
        idx = rng.integers(0, len(free_cells))
        y, x = free_cells[idx]
        return (int(y), int(x))

    return goal_generator


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-m",
        "--map-file",
        type=Path,
        default=Path(__file__).parent / "assets" / "tunnel.map",
    )
    parser.add_argument(
        "-i",
        "--scen-file",
        type=Path,
        default=Path(__file__).parent / "assets" / "tunnel.scen",
    )
    parser.add_argument(
        "-N",
        "--num-agents",
        type=int,
        default=2,
    )
    parser.add_argument(
        "-o",
        "--output-file",
        type=str,
        default="lifelong_output.txt",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        type=int,
        default=1,
    )
    parser.add_argument("-s", "--seed", type=int, default=0)

    # 🔥 новое
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="сколько шагов симуляции делать",
    )

    parser.add_argument(
        "-t",
        "--time_limit_ms",
        type=int,
        default=3000,
    )

    args = parser.parse_args()

    # === загрузка ===
    grid = get_grid(args.map_file)
    starts, goals = get_scenario(args.scen_file, args.num_agents)

    rng = np.random.default_rng(args.seed)
    goal_generator = make_random_goal_generator(grid, rng)

    # === запуск ===
    planner = LaCAM()

    solution = planner.lifelong_solve_replanning(
        grid=grid,
        starts=starts,
        initial_goals=goals,
        goal_generator=goal_generator,
        steps=args.steps,
        time_limit_ms=args.time_limit_ms,
        seed=args.seed,
        verbose=args.verbose,
    )

    # ⚠️ validate_mapf_solution НЕ используем
    # потому что цели меняются на лету

    # === сохранение ===
    save_configs_for_visualizer(solution, args.output_file)

    print(f"Lifelong simulation finished. Steps: {len(solution)}")
