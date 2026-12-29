"""python tests/test_sim.py --meshes path/to/collision_meshes [--device cpu]
Goals, resets, uneven teams, saved games; with a card also: the card and the processor give the same games (the same code, but sines and
powers may be rounded differently in the last digit, so one decision of 8 ticks from many states is compared with a small tolerance)."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bathysphere import DefaultReward, Env, LookupTableAction, make_sim, pack_states  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--meshes", required=True)
p.add_argument("--device", default="cuda")
a = p.parse_args()
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, flush=True)


def crowd(n, blue, orange, seed):
    """cars in a ring around the ball, driving at it: many touches, bumps and demolitions"""
    g, C = torch.Generator().manual_seed(seed), blue + orange
    mid = (torch.rand(n, 2, generator=g) - 0.5) * torch.tensor([6000.0, 8600.0])
    turn = torch.arange(C) * 6.2832 / C
    away = torch.stack([turn.cos(), turn.sin()], -1)[None].expand(n, C, 2)
    zero = torch.zeros(n, C, 3)
    pos, vel, fwd, up = zero.clone(), zero.clone(), zero.clone(), zero.clone()
    pos[..., :2] = (mid[:, None] + 420 * away).clamp(-4600, 4600)
    pos[..., 0].clamp_(-3600, 3600)
    pos[..., 2], up[..., 2] = 17, 1
    vel[..., :2], fwd[..., :2] = -away * 2300 * torch.rand(n, C, 1, generator=g), -away
    ball = torch.cat([mid, 95 + 500 * torch.rand(n, 1, generator=g)], 1)
    return pack_states(ball, torch.randn(n, 3, generator=g) * 700, torch.zeros(n, 3), pos, vel, zero, fwd, up, torch.full((n, C), 100.0), torch.ones(n, C))


table = LookupTableAction("cpu").table
every = lambda n: torch.ones(n, dtype=torch.bool, device=a.device)

# goals and resets
sim = make_sim(a.meshes, 4, 2, 8, device=a.device)
s = crowd(4, 1, 1, 0)
s[:, :9] = torch.tensor([0, 4900.0, 300, 0, 3000, 0, 0, 0, 0])
s[1, 1], s[1, 4] = -4900, -3000
s[:, 9:12], s[:, 30:33] = torch.tensor([2000.0, 0, 17]), torch.tensor([-2000.0, 0, 17])
sim.set_states(every(4), s)
goal = torch.zeros(4, dtype=torch.long)
for _ in range(6):
    goal = torch.maximum(goal, sim.step(torch.zeros(4, 2, 8, device=a.device)).cpu().long())
check("ball in the orange goal = 1, in the blue goal = 2", goal.tolist() == [1, 2, 1, 1])
v = sim.reset(torch.tensor([True, False, True, True], device=a.device))
check("reset(mask) starts only those games anew", (v.ball_pos[:, 1].cpu() == 0).tolist() == [True, False, True, True])

for blue, orange in ((1, 1), (2, 2), (3, 3), (1, 2), (3, 1)):
    n, C, g = 48, blue + orange, torch.Generator().manual_seed(7)
    sim = make_sim(a.meshes, n, C, 4, device=a.device, n_blue=blue)
    v = sim.set_states(every(n), crowd(n, blue, orange, 1).to(a.device))
    check(f"{blue}v{orange}: teams", v.team[0].tolist() == [0.0] * blue + [1.0] * orange)
    start = sim.get_words()
    plays = [table[torch.randint(90, (n, C), generator=g)] for _ in range(60)]

    def play(x, device):
        out = []
        for k in range(150):
            x.step(plays[k // 3].to(device))
            out.append(x.export() and x.state.cpu().clone())
        return torch.stack(out)

    first = play(sim, a.device)
    end = sim.get_words().cpu()
    check(f"{blue}v{orange}: numbers are finite, touches and demolitions happen", bool(first.isfinite().all()) and bool(sim.view().demo_count.sum() > 0 or C == 2))
    sim.set_words(start)
    check(f"{blue}v{orange}: a saved game played again is the same", bool((play(sim, a.device) == first).all()))
    if a.device != "cpu":
        n, flags = 1024, [i for i in range(9 + 32 * C + 34) if i >= 9 and i < 9 + 32 * C and (i - 9) % 32 in (16, 18, 19, 20, 21, 23, 24, 25)]
        card, cpu = (make_sim(a.meshes, n, C, 8, device=d, n_blue=blue) for d in (a.device, "cpu"))
        good = total = same = 0
        for r in range(4):
            v = card.set_states(every(n), crowd(n, blue, orange, 10 + r))
            for _ in range(r * 8):                               # rounds 1 to 3: from the middle of play
                card.step(table[torch.randint(90, (n, C), generator=g)].to(a.device))
            cpu.set_words(card.get_words())
            acts = table[torch.randint(90, (n, C), generator=g)]
            ga, gc = card.step(acts.to(a.device)).cpu(), cpu.step(acts)
            card.export(), cpu.export()
            x, y = card.state.cpu(), cpu.state
            gap = (x - y).abs()
            at = lambda k: torch.cat([gap[:, k:k + 3], *(gap[:, 9 + 32 * c + k:12 + 32 * c + k] for c in range(C))], 1).amax(1)
            good += int(((at(0) <= 0.01) & (at(3) <= 0.1) & (at(6) <= 0.001) & (gap[:, flags].amax(1) == 0) & (ga == gc)).sum())
            total += n
        check(f"{blue}v{orange}: card = processor after 8 ticks in {100 * good / total:.2f}% of {total} states (99.9% asked)", good >= 0.999 * total)

# wrong inputs are refused
def refused(f):
    try:
        f()
    except (ValueError, RuntimeError, OSError):
        return True
    return False


sim = make_sim(a.meshes, 4, 2, 8, device=a.device)
w = sim.get_words()
check("wrong inputs are refused", all(map(refused, (
    lambda: sim.set_words(w, torch.tensor([-1, 0, 0, 0])), lambda: sim.set_words(w, torch.tensor([0])), lambda: sim.set_words(w[:, 1:]),
    lambda: sim.set_states(every(4), torch.zeros(2, 51)), lambda: sim.set_states(every(4), torch.zeros(4, 5)),
    lambda: make_sim("/no/such/folder", 4, device=a.device)))))
s[:, 10] = s[:, 31] = -3000                                    # nobody near the ball
sim.set_states(every(4), s)
r = 0
for _ in range(6):
    g = sim.step(torch.zeros(4, 2, 8, device=a.device))
    if int(g[0]) == 1:
        r = DefaultReward(w_touch=0, w_vel_to_ball=0)(sim.export(), g)[0].tolist()
        break
check("goal reward: +10 and -10", r == [10.0, -10.0])

# the training environment
for teams in ((1, 1), (2, 3)):
    env = Env(a.meshes, 8, teams=teams, timeout_seconds=2, device=a.device)
    obs, ends = env.reset(), 0
    for _ in range(40):
        obs, r, term, trunc, goal = env.step(torch.randint(env.actions.n, (env.n_agents,), device=a.device))
        ends += int(trunc.sum())
    check(f"Env {teams[0]}v{teams[1]}: shapes, time limit", obs.shape == (8 * sum(teams), env.obs_size) and r.shape == (8 * sum(teams),) and ends == 8 * sum(teams))
print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bad > 0)
