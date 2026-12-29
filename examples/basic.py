"""The simulator in one page: a simple bot that drives at the ball, against a car that does nothing.

    python examples/basic.py --meshes path/to/collision_meshes               # graphics card
    python examples/basic.py --meshes path/to/collision_meshes --device cpu  # processor (build_cpu.sh)
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bathysphere import make_sim, pack_states  # noqa: E402


def chase(s):
    """Controls [n_sims, n_cars, 8] for every car: full throttle, steer at the ball, boost when it is ahead."""
    to_ball = s.ball_pos[:, None] - s.car_pos
    right = torch.linalg.cross(s.car_up, s.car_forward)
    angle = torch.atan2((to_ball * right).sum(-1), (to_ball * s.car_forward).sum(-1))
    c = torch.zeros(*s.boost.shape, 8, device=s.boost.device)   # throttle steer pitch yaw roll jump boost handbrake
    c[..., 0] = 1
    c[..., 1] = (3 * angle).clamp(-1, 1)
    c[..., 6] = angle.abs() < 0.2
    c[..., 7] = angle.abs() > 1.6
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meshes", required=True, help="folder with soccar/mesh_*.cmf")
    p.add_argument("--device", default="cuda")
    p.add_argument("--sims", type=int, default=64)
    p.add_argument("--seconds", type=int, default=60)
    a = p.parse_args()

    # 1. play: 64 games of 1v1, a new decision every 8 ticks (15 times a second)
    sim = make_sim(a.meshes, a.sims, n_cars=2, tick_skip=8, device=a.device)
    s, goals, touches = sim.reset(), torch.zeros(3, dtype=torch.long), 0
    for _ in range(a.seconds * 15):
        controls = chase(s)
        controls[:, 1] = 0                                      # car 1 (orange) stands still
        goal = sim.step(controls)
        s = sim.export()
        touches += int(s.touched[:, 0].sum())
        goals += torch.bincount(goal.long(), minlength=3).cpu()
        if (goal > 0).any():
            s = sim.reset(goal > 0)                             # new kickoff where someone scored
    print(f"{a.sims} games of {a.seconds} s: {goals[1]} goals for the bot, {goals[2]} own goals, {touches} steps with a touch")

    # 2. your own starting positions: the ball in the air above the middle, blue below it, orange at its goal
    n, d = a.sims, a.device
    row = lambda *x: torch.tensor(x, device=d, dtype=torch.float32).expand(n, len(x))
    cars = lambda blue, orange: torch.stack([row(*blue), row(*orange)], 1)
    still = cars((0, 0, 0), (0, 0, 0))
    states = pack_states(row(0, 0, 1000), row(0, 500, 300), row(0, 0, 0), cars((0, -1000, 17), (0, 4600, 17)), still, still,
                         cars((0, 1, 0), (0, -1, 0)), cars((0, 0, 1), (0, 0, 1)), row(100, 33), row(1, 1))
    s = sim.set_states(torch.ones(n, dtype=torch.bool, device=d), states)

    # 3. where will the ball be? 8 points, 0.25 s apart; then check the last one by playing 2 s
    ahead = sim.ball_pred(advance=False)[0].clone()
    for _ in range(30):
        sim.step(torch.zeros(n, 2, 8, device=d))
    s = sim.export()
    print("ball in 2 s, predicted:", [round(x, 1) for x in ahead[7, :3].tolist()], "played:", [round(x, 1) for x in s.ball_pos[0].tolist()])

    # 4. save a whole game and copy it into every sim, for example to try many moves from one position
    saved = sim.get_words()
    s = sim.set_words(saved, torch.zeros(n, dtype=torch.long, device=d))
    print("game 0 is now in every sim:", bool((s.car_pos == s.car_pos[0]).all()))


if __name__ == "__main__":
    main()
