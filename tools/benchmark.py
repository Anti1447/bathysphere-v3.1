"""Speed and memory of the simulator alone, random actions, on the graphics card (or --device cpu).

    python tools/benchmark.py --meshes path/to/collision_meshes [--sims 16384 --tick-skip 8]
    python tools/benchmark.py --meshes ... --repo path/to/original/Bathysphere     # the same measurement with the original, for comparison

Game ticks per second = games x ticks (120 a second of play). After the start, 600 steps are played first, so that the cars are spread over the
field. Run it with nothing else on the card.
"""
import argparse
import os
import sys
import time

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meshes", required=True)
    p.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), help="folder that holds the package bathysphere")
    p.add_argument("--device", default="cuda")
    p.add_argument("--sims", type=int, default=16384)
    p.add_argument("--tick-skip", type=int, default=8)
    p.add_argument("--seconds", type=float, default=5, help="measured time per mode")
    p.add_argument("--warm", type=int, default=600, help="steps before the measurement")
    a = p.parse_args()
    sys.path.insert(0, a.repo)
    import bathysphere as B
    ours = hasattr(B, "make_sim")
    cuda = a.device != "cpu"
    wait = torch.cuda.synchronize if cuda else lambda: None
    used = lambda: (lambda f, t: t - f)(*torch.cuda.mem_get_info()) / 2**30 if cuda else 0.0
    if cuda:
        torch.zeros(1, device="cuda")
        print(torch.cuda.get_device_name(), "| torch", torch.__version__)
    base = used()
    table = B.LookupTableAction(a.device).table
    print(f"{'this version' if ours else 'original'}: {a.sims} games, tick skip {a.tick_skip}\nmode   million game ticks/s   times real time   card memory")
    for blue, orange in ((1, 1), (2, 2), (3, 3)) + (((1, 2),) if ours else ()):
        cars = blue + orange
        torch.manual_seed(0)
        sim = B.make_sim(a.meshes, a.sims, cars, a.tick_skip, device=a.device, n_blue=blue) if ours else B.Sim(a.meshes, a.sims, cars, a.tick_skip)
        acts = [table[torch.randint(0, len(table), (a.sims, cars), device=a.device)] for _ in range(64)]

        def play(k):
            goal = sim.step(acts[k % 64])
            if ours:                       # the original starts the next kickoff inside the step
                sim.reset(goal > 0)

        for k in range(a.warm):
            play(k)
        wait()
        t, n = time.perf_counter(), 0
        while time.perf_counter() - t < a.seconds:
            for _ in range(8 if cuda else 1):
                play(n)
                n += 1
            wait()
        v = n * a.sims * a.tick_skip / (time.perf_counter() - t)
        print(f"{blue}v{orange}  {v / 1e6:18.2f} {v / 120:18,.0f} {used() - base:12.2f} GB", flush=True)
        sim.close()
        del sim, acts
        if cuda:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
