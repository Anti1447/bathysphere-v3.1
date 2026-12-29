"""Which of two saves of train_gco.py is better? Kickoff games of 45 s against each other, both always play their best action.

    python examples/gco/compare.py --meshes path/to/collision_meshes A.pt B.pt [--games 4096]

Prints B's share of the goals with its 95% interval. The interval covers chance in the games, not chance in training: another random start of the same
recipe can come out quite different.
"""
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_gco import Games, Net  # noqa: E402


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("--meshes", required=True)
    p.add_argument("--games", type=int, default=4096)
    p.add_argument("--seconds", type=float, default=45)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    saves = [torch.load(f, map_location=a.device, weights_only=True) for f in (a.a, a.b)]
    assert saves[0]["tick_skip"] == saves[1]["tick_skip"], "the two decide at different rates"
    g = Games(a.meshes, a.games, saves[0]["tick_skip"], a.seed, a.device)
    g.new_bank(0)
    g.kickoffs = 1.0
    nets = []
    for s in saves:
        net = Net(g.builder.size, g.actions.n, s["size"], a.device)
        net.load_state_dict(s["net"])
        nets.append(net)
    b_blue = torch.arange(a.games, device=a.device) % 2 == 0          # B plays blue in every other game
    b_cars = torch.stack([b_blue, ~b_blue], 1).flatten()
    obs, won, lost = g.reset(), 0, 0
    for _ in range(int(a.seconds * g.per_second)):
        act = torch.where(b_cars, nets[1].logp(obs).argmax(1), nets[0].logp(obs).argmax(1))
        obs, _, _, goal, *_ = g.step(act, 1.0)
        won += int(((goal == 1) & b_blue | (goal == 2) & ~b_blue).sum()); lost += int(((goal == 2) & b_blue | (goal == 1) & ~b_blue).sum())
    n = won + lost
    share = won / max(n, 1)
    z = 1.96**2 / max(n, 1)                                          # Wilson's interval: also right near 0% and 100%
    mid, half = (share + z / 2) / (1 + z), 1.96 * math.sqrt(share * (1 - share) / max(n, 1) + z / max(n, 1) / 4) / (1 + z)
    print(f"A {saves[0]['steps']:,} steps, B {saves[1]['steps']:,} steps, {a.games} games of {a.seconds:g} s")
    print(f"B against A: {won}-{lost}, {100 * share:.2f}% of the goals (95% interval {100 * (mid - half):.2f} to {100 * (mid + half):.2f}%)")


if __name__ == "__main__":
    main()
