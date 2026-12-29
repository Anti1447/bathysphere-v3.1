"""How closely does the simulator follow the real game and RocketSim 0.4.0?

210 short recordings of the real game (tests/data/real_game.npz, Octane only): every scene starts from the recorded state, then only the
recorded controls are given. Error = the largest distance of the ball and the two cars from the recording, in uu (1 uu = 1 cm in the game).
RocketSim 0.4.0's own run of the same scenes is stored in tests/data/rocketsim_v3.npz.

    python tools/parity.py --meshes path/to/collision_meshes [--device cpu]
"""
import argparse
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bathysphere import make_sim  # noqa: E402


def group(name):
    for pattern, g in ((r"bump|demo|body|car_|hit", "cars hitting cars"), (r"fuzz", "random controls"), (r"autoflip|autoroll|roof", "roof and auto-flip"),
                       (r"ball_(flight|curve|edge|corner|roll|bounce)", "ball alone"), (r"ball|air_hit|dribble|pinch|wheels", "car and ball")):
        if re.match(pattern, name):
            return g
    return "driving, jumps, flips"


def scenes():
    d = np.load(os.path.join(ROOT, "tests/data/real_game.npz"))
    ticks = d["ticks"].astype(int)
    rows, ends = np.cumsum(ticks // 10 + 1), np.cumsum(ticks)
    out = []
    for i in np.flatnonzero(d["body"] == 0):                    # 0 = Octane
        out.append((str(d["name"][i]), d["start"][i], d["controls"][ends[i] - ticks[i]:ends[i]], d["positions"][rows[i] - ticks[i] // 10 - 1:rows[i]].reshape(-1, 3, 3)))
    return out


def replay(meshes, device, S):
    """-> per scene [every 10 ticks, 3 objects, 3]"""
    n, T = len(S), max(len(s[2]) for s in S)
    q = torch.from_numpy(np.stack([s[1] for s in S])).float()
    states, controls = torch.zeros(n, 9 + 42), torch.zeros(T, n, 16)
    states[:, :9] = q[:, :9]
    for c in (0, 1):                                            # recording: 22 values a car, set_states: 21
        a, o = q[:, 9 + 22 * c:31 + 22 * c], states[:, 9 + 21 * c:30 + 21 * c]
        o[:, :17] = a[:, :17]
        o[:, 18] = ((a[:, 16] < 0.5) & (a[:, 17] < 0.5)).float()   # in the air without a flip left
    for k, s in enumerate(S):
        controls[:len(s[2]), k] = torch.from_numpy(s[2]).float()
    controls = controls.view(T, n, 2, 8).to(device)
    sim = make_sim(meshes, n, 2, tick_skip=1, device=device)
    sim.set_states(torch.ones(n, dtype=torch.bool, device=device), states.to(device))
    see = lambda s: torch.cat([s.ball_pos[:, None], s.car_pos], 1).cpu().numpy().copy()
    seen = [see(sim.view())]
    for t in range(T):
        sim.step(controls[t])
        if (t + 1) % 10 == 0:
            seen.append(see(sim.export()))
    seen = np.stack(seen, 1)
    return [seen[k, :len(s[3])] for k, s in enumerate(S)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meshes", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--check", action="store_true", help="fail when the result is worse than published")
    a = p.parse_args()
    S = scenes()
    r = np.load(os.path.join(ROOT, "tests/data/rocketsim_v3.npz"))["positions"].reshape(-1, 3, 3)
    cut = np.cumsum([len(s[3]) for s in S])
    v3 = [r[e - len(s[3]):e] for e, s in zip(cut, S)]
    ours = replay(a.meshes, a.device, S)
    real, G = [s[3] for s in S], np.array([group(s[0]) for s in S])
    err = lambda A, B: [np.linalg.norm(x - y, axis=2).max(1) for x, y in zip(A, B)]
    at = lambda E, k: np.array([e[min(k, len(e) - 1)] for e in E])
    cols = {"this simulator / real game": err(ours, real), "RocketSim 0.4.0 / real game": err(v3, real), "this simulator / RocketSim 0.4.0": err(ours, v3)}
    print(f"error after 1 s (shorter scenes: at their end) in uu, half of the scenes / 90% of them below\n{'':24s}{'scenes':>7s}" + "".join(f"{k:>34s}" for k in cols))
    for g in (*sorted(set(G)), "all"):
        m = G == g if g != "all" else G == G
        print(f"{g:24s}{m.sum():7d}" + "".join(f"{np.median(at(E, 12)[m]):25.2f} / {np.quantile(at(E, 12)[m], 0.9):6.2f}" for E in cols.values()))
    print("within 2 uu to the end:  " + ", ".join(f"{k}: {100 * np.mean([e.max() < 2 for e in E]):.0f}%" for k, E in cols.items()))
    if a.check:
        e = at(cols["this simulator / real game"], 12)
        ok = np.median(e) <= 0.02 and np.quantile(e, 0.9) <= 1.5
        print("PASS" if ok else "FAIL")
        sys.exit(not ok)


if __name__ == "__main__":
    main()
