# Bathysphere, RocketSim v3 version

A Rocket League simulator that runs thousands of games at once on one graphics card, for training bots. This is a **modified copy** of
[Bathysphere](https://github.com/NotFabii/Bathysphere) by NotFabii (Apache 2.0). The original follows RocketSim 2.2.1. This one follows
**RocketSim 0.4.0**, which is much closer to the real game. [CHANGES.md](CHANGES.md) lists everything that is different.

No trained bots and no game files are included.

## How accurate is it?

210 short recordings of the real game (Octane). Each starts from the recorded position, then only gets the recorded controls. The table shows
how far the ball or a car is off **after 1 second**, in uu (a ball is 183 uu wide): half of the scenes are below the first number, 90% below
the second. 127 of the 210 scenes are shorter than 1 second (0.3 s at least); for those it is the error at their end.

| scenes (half / 90% below, uu) | count | **this simulator** | RocketSim 0.4.0 |
|---|---|---|---|
| ball alone | 32 | 0.01 / 0.0 | 0.01 / 0.0 |
| car and ball | 34 | 0.02 / 4.2 | 0.01 / 1.1 |
| cars hitting cars | 80 | 0.01 / 0.7 | 0.01 / 0.3 |
| driving, jumps, flips | 35 | 0.00 / 0.0 | 0.00 / 0.0 |
| random controls | 8 | 0.01 / 0.1 | 0.01 / 0.0 |
| roof and auto-flip | 21 | 0.91 / 3.8 | 0.91 / 3.8 |
| **all** | **210** | **0.01 / 1.1** | **0.01 / 0.7** |
| stays within 2 uu to the end of the scene | 210 | **90%** | 92% |

On the same scenes, the original library (RocketSim 2.2.1 rules) gave 5.6 / 153.6 uu and stayed within 2 uu in 26% of them. That number is from
our own earlier measurement and is not part of the script.

Rebuild the table yourself: `python tools/parity.py --meshes <meshes>`. The recordings come from
[EclipseRL](https://github.com/NotFabii/EclipseRL), the successor of Bathysphere.

## How fast is it?

Simulator alone, 16,384 games, 8 ticks a step, random actions, RTX 3090 limited to 200 W (average of two runs):

| mode | original Bathysphere | **this version** | difference |
|---|---|---|---|
| 1v1 | 18.9M game ticks/s | **12.8M** | -32% |
| 2v2 | 12.0M | **7.9M** | -34% |
| 3v3 | 8.9M | **5.7M** | -36% |
| 1v2 | not possible | **9.7M** | |
| card memory, 1v1 | 10.3 GB | **3.5 GB** | -66% |

**This version is about a third slower.** That is the price of the more accurate physics. 12.8M ticks a second is still about 107,000 times
real time.

`python tools/benchmark.py --meshes <meshes>` measures your own card. With `--repo path/to/original/Bathysphere` it measures the original in the same way.

## Compared with EclipseRL

[EclipseRL](https://github.com/NotFabii/EclipseRL) is the successor of Bathysphere by the same author. Measured on 2026-12-29.

**Accuracy**, the same 210 Octane recordings as above (they come from EclipseRL), error after 1 second in uu:

| | **this simulator** | EclipseRL 2.1.0 | EclipseRL 2.2.1 | RocketSim 0.4.0 |
|---|---|---|---|---|
| half / 90% of the scenes below | **0.01 / 1.1** | 0.27 / 13.2 | 0.19 / 1.9 | 0.01 / 0.7 |
| stays within 2 uu to the end of the scene | **90%** | 73% | 80% | 92% |
| EclipseRL's 116 recorded demolition crashes: right car, right moment (within 2 ticks) | 113 | 97 | 113 | not measured |

Roof and auto-flip scenes are about level (0.91 / 3.8 here, 0.84 / 3.9 in 2.2.1). All replays ran on the processor, with the same physics code that runs on the
card. The script for the EclipseRL columns is not part of this repository.

**Speed**, RTX 3090 limited to 200 W, 16,384 games, 8 ticks a step, in game ticks/s. EclipseRL is about twice as fast:

| mode | **this simulator** | EclipseRL 2.1.0 |
|---|---|---|
| 1v1 | 12.8M | **24.8M** |
| 2v2 | 7.9M | **16.1M** |
| 3v3 | 5.7M | **11.3M** |

Each was measured with its own benchmark script. 2.2.1 has not been measured on this card.

**Features**

| only here | only in EclipseRL |
|---|---|
| RocketSim 0.4.0 rules | all six hitboxes |
| runs on the processor from Python too | training on several cards |
| copy a whole game into any number of sims | export to RLBot |
| wavedash detector | attention networks, faster training code |
| GCO recipe and research notes | ready-made start situations, Elo ratings |

Both have uneven teams, delayed actions, ball prediction and Muon (here in `examples/gco`). Take this one when accuracy matters most, EclipseRL when speed, other cars
or several cards do.

## What you need

- An NVIDIA card (RTX 20 or newer), CUDA Toolkit 12.x, CMake 3.24+, a C++17 compiler, Python 3.10+ with PyTorch
  (`examples/gco` needs PyTorch 2.9 or newer)
- **The collision meshes of Rocket League.** They are game data and not included. Dump them from your own copy of the game with
  [RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper). `<meshes>` is the folder that has `soccar/mesh_*.cmf` in it, the
  same one RocketSim uses.

Tested on Linux (Ubuntu 24.04 in WSL2) with an RTX 3090. `build.ps1` for Windows comes from the original and is not tested with these changes.

## Build

```bash
./build.sh         # for the card in this PC, a few minutes
./build_cpu.sh     # optional: the same simulator on the processor, no CUDA needed
```

## Use it

```python
import torch
from bathysphere import make_sim

sim = make_sim("path/to/collision_meshes", n_sims=4096, n_cars=2, tick_skip=8)   # device="cpu" for the processor
state = sim.reset()                                  # random kickoffs
controls = torch.zeros(4096, 2, 8, device="cuda")    # throttle steer pitch yaw roll jump boost handbrake
controls[..., 0] = 1
for _ in range(100):
    goal = sim.step(controls)                        # 0 no goal, 1 blue scored, 2 orange scored
    state = sim.export()                             # state.ball_pos, state.car_pos, state.boost, state.touched, ...
    if (goal > 0).any():
        state = sim.reset(goal > 0)                  # new kickoff where someone scored
```

- **[examples/basic.py](examples/basic.py)**: a small bot that chases the ball, your own starting positions, ball prediction, saving and copying games
- **[examples/train.py](examples/train.py)**: self-play training with PPO, simple on purpose:
  `python examples/train.py --meshes <meshes> --sims 2048 --modes 1,2,3`
- **[examples/gco](examples/gco)**: 1v1 from goals and concedes only, from random weights, in self-play: our best recipe so far, and a script that plays two saves
  against each other. **[docs/GCO_RESEARCH.md](docs/GCO_RESEARCH.md)** has what we tried and what it did

Cars `0` to `n_blue - 1` are blue, the rest orange. For uneven games: `make_sim(..., n_cars=5, n_blue=2)` is 2v3.

## Tests

```bash
python tests/test_sim.py --meshes <meshes>                 # with both builds: also card against processor
python tests/test_sim.py --meshes <meshes> --device cpu
python tools/parity.py --meshes <meshes> --check
```

## Limits

- Soccar and the Octane hitbox only; no timer, overtime or mutators
- Roof and auto-flip scenes are the weakest group, as in RocketSim itself
- A few scenes with several contacts at once drift away from RocketSim (see the 90% column)
- `ball_pred` on the card extends its last forecast while the ball stays within 1 uu of it, so it can differ a little from the processor's,
  more after bounces
- The ball never falls asleep after a kickoff or `set_states`
- In the source, the branches without `BSIM_V3_MODE` are the original 2.2.1 rules. They are kept for reference and not tested here

## License

Apache License 2.0, as the original: [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Rocket League is a
trademark of Psyonix. This project is not connected with Psyonix or with the authors of Bathysphere, EclipseRL or RocketSim.
