# What is different from the original

Base: [Bathysphere](https://github.com/NotFabii/Bathysphere), commit `1898e10` (2026-12-15), Apache License 2.0. Its author has since released
a successor, [EclipseRL](https://github.com/NotFabii/EclipseRL).

**Physics: RocketSim 0.4.0 instead of 2.2.1**
- Order of the tick, wheel, steering and engine rules, friction curves
- Jump, flip, auto-flip, boost and supersonic rules; speed limits at the start of the tick
- Positions, speeds and rotations rounded at the start of each tick, as the game's network data is
- Ball against the arena: contact choice and order; the ball does not freeze at zero speed
- Boost pads: pickup area, moment and cooldown
- Bumps and demolitions
- Wheels also touch the ball and other cars, so flip resets work

**Simulator**
- Uneven teams: 1 to 3 cars on each side
- `set_states`: start from your own positions
- `get_words` / `set_words`: save a whole game and copy it into any number of sims
- `ball_pred`: the ball's path for the next 2 s
- `step(controls, late, switch_tick)`: change the controls in the middle of a step, for delayed actions
- More values per car: air time, demolitions, last touch, flipping, on its roof, jumped, and a wavedash detector
- Boost pads report how long they are still away
- 1v1 with 16,384 games takes 3.5 GB of card memory instead of 10.3: contact arrays are in one buffer instead of on every thread's stack
- The same code also builds for the processor (`build_cpu.sh`)
- **A goal no longer starts a kickoff by itself: call `sim.reset(goal > 0)`.** `Env` does that for you

**New:** `examples/basic.py`, `examples/gco/`, `docs/GCO_RESEARCH.md`, `tools/`, `tests/`, the processor version.

**Left as it was:** `ppo.py`, and the default observations, actions and rewards, apart from uneven teams and the step of
a goal: rewards now see the moment of the goal instead of the next kickoff, and the ball-to-goal reward is 0 on that step.
