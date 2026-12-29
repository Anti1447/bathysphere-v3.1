# Learning Rocket League from goals only: what worked for us

**Goals and concedes only (GCO)** means that the bot is paid +1 for a goal, -1 for a goal against, and nothing else. It is the cleanest target: no reward
to farm, no opinion about how the game should be played. It is also hard to start from, because a random bot almost never scores.

These are our notes from more than 20 training runs on one RTX 3090 (limited to 200 W), December 2026. All of them are **from random weights, in self-play**, and
all tests in the tables are 1v1.
Outside bots were used only to measure, never to train.

**What to keep in mind**
- These bots are young: 200M to 600M steps. The best one in this table takes **2% of the goals against Nexto**, a strong public bot (600M steps, started with
  the four simple helper rewards). This is about learning fast early,
  not about a finished bot.
- Most tests are **one training run per setting**. Another random start can change a result a lot (see "Noise"). The tests marked **(2)** were done with two.
- The numbers were made with our own trainer. `examples/gco/train_gco.py` is a new, shorter version of it with other inputs, simpler starting
  positions and rewritten helper rewards. **It has not been trained to these step counts yet, so expect other numbers.** What we have checked: 30M steps of
  phase A (41 touches a minute at 25M steps, 69 at 30M; our own trainer had 18 to 19 there) and then 14M steps of phase B at full size, entered early at 30M and with the critic
  alone for 4M steps instead of 20M. Its save at 30M beat its save
  at 10M by 214 goals to 0. Touches rise faster than in our runs, so watch for touch farming (point 6 below).

- **The recipe below puts together the best setting of each test. That exact combination has not been run to the end yet.** The long fade (to 400M) was tested with the four simple
  helper rewards, and the longer list of helper rewards was tested with the short fade (to 150M).

## The recipe

| | Phase A: 0 to 50M steps | Phase B: from 50M |
|---|---|---|
| Reward | goal 150 + helper rewards | goal +1, concede -1, helpers at 15% falling to 0 at 400M |
| Games at once | 1,024 | 18,432 |
| Steps per round | 200,000 | 2,000,000 |
| Minibatch, passes | 12,500, three | 25,000, one |
| Optimizer | Adam, 5e-4 | Muon for the hidden layers, Adam for the rest |
| Learning rate, policy / critic | 5e-4 / 5e-4 | 1e-4 / 4e-4, Muon at twice that |
| Entropy bonus | 0.01 | 0.004 |
| Gamma (half-life), lambda | 0.995 (4.6 s), 0.95 | 0.99928 (32 s), 0.99 |
| Critic | | new at 50M; trains alone for 20M steps |
| Optimistic critic | off | on, 15% |

In both phases: 30 decisions a second (4 ticks), 15% of the games against older versions of itself (one every 25M steps, the newest 32), gradients clipped at
0.5, PPO clip 0.2, policy with 6 layers of 1,280, a separate critic with 2 of 1,536 and 4 of 2,048. A game ends after a goal, 20 s without a touch or 5 minutes.

**At 8 ticks a decision** use gamma 0.990025 and 0.998557: the same half-lives in seconds (`--tick-skip 8` does it). We have not finished a run with it yet.

**Where games start** matters when only goals pay. At first half of the games start with the ball near a goal, 10% with a kickoff. By 600M steps
that moves to 10% near a goal and 30% kickoffs. The rest are loose balls, random positions and balls in the air.

**Helper rewards of phase A** (goal = 150): touch 15 and speed towards the ball 3 per decision; ball closer to their goal 75, car energy 75, height near a
high ball 75, aerial touch 120, demolition 37.5, faster ball by a touch 10, boost pickup 6, being near the ball 4. The ones about position are potentials: going there
and back pays nothing. We also had rewards for saves, kickoffs, wasted time and pressure; each was under 1% of the reward and is left out of the script.

**The optimistic critic.** Two extra critics learn what happens from here *on a good day* instead of on average. Where that is far above the average,
there is something to learn, and the policy gets a small push towards such situations. It was on from 50M in every run of the tables. **We never ran the same recipe without
it, so we can't say how much it helps.**

## What we tested

Every line: 4,096 kickoff games of 45 s, best action, new version against the old recipe of that moment. The number is the new version's **share of the goals**; 50% is
a tie. The interval in brackets covers luck in the games only. All at 200M steps unless noted. **(2)**: done from two random starts, both shown.

### Kept

| Change | Share of goals |
|---|---|
| Muon instead of Adam for the hidden layers | **71.7%** (±1.2) |
| The helper rewards above instead of four simple ones (goal, touch, speed to ball, ball speed to goal) | **72.0%** (±1.2) |
| Helpers fading out from 50M to 150M instead of stopping at 50M | **55.8%** (±1.7) |
| Fading out until 400M instead of 150M, both at 600M steps | **63.4%** (±1.6) |
| One pass over the data instead of three, **same training time**: 358M and 374M steps against 201M (2) | **66.2%** (±1.1) and **96.4%** (±0.3) |
| Muon at twice the learning rate | 49.8% (±1.3): a tie; kept because it did better against outside bots |

### Not kept

| Change | Share of goals |
|---|---|
| Touch and speed to the ball starting at half weight and gone by 50M, the other helpers as before | 0.9% (±0.2) |
| Touch and speed to the ball at half weight, the other helpers as before | 6.9% (±0.5) |
| 1M steps a round, with 9,216 games | 2.2% (±0.3) |
| 4M steps a round | 25.2% (±1.2) |
| Muon from the first step, at Adam's rate (its updates were 7 to 8 times as large) | 13.0% (±0.9) |
| AdaMuon instead of Muon, 358M steps | 25.8% (±1.3) |
| Minibatches of 12,500 instead of 25,000 in phase B | 40.6% (±1.4) |
| Entropy bonus 0.006 instead of 0.004, at 357M and 373M steps (2) | 51.9% (±1.4) and 27.1% (±1.2) |

## What we learned

1. **The start decides a lot.** Halving only the two rewards that send a random bot to the ball lost almost every goal later (0.9% and 6.9%). A bot that leaves phase A with few touches and high entropy did not recover on goals alone.
2. **Don't switch to goals only with the settings of the start.** With an entropy bonus of 0.01, a rate of 3e-4 and rounds of 500,000 steps, a bot unlearned
   in 20M steps what the helpers had taught: from 23 touches a minute to 4. From the same save, the phase B settings kept its play.
3. **Compare at equal time, not only at equal steps.** At equal steps three passes won with Muon at twice the rate (69.7%) and lost at the normal rate (44.5%); at equal time
   they lost clearly. More passes use the same data better, but
   new data was cheaper here.
4. **Check how far each update moves the policy.** We log the KL divergence between before and after. If two settings differ by more than about 2 times there,
   the test compares step sizes and not the idea. Our "Muon from the first step" is such a case: it says nothing about Muon with a fitting rate.
5. **Beating itself is not getting better.** One early run (partly trained in 2v2 and 3v3 too) beat its version of 190M steps before with 72% of the goals and fell from 2.1% to 0.2% against
   Nexto in the same time. Watch an outside bot, but don't train on it if you want clean self-play.
6. **Touches can be farmed.** With 15 per decision with a touch for 200M steps, a bot learned to keep contact with the ball: from 12 to 46 touches a minute, with no more goals.
   50M steps of it were fine.
7. **Goals in training say little.** Two versions scored the same number of goals in self-play while one lost 27 to 73 against the other.

## Noise

Same recipe, same comparison, other random start: 66% became 96%, and 52% became 27%. The direction held in one case and turned in the other. A gap of
a few percent from one run per setting means nothing, however small the interval of the games is. If you can afford it, run at least two starts.

## Cost

On an RTX 3090 at 200 W: phase A about 25 minutes, phase B about 80,000 to 90,000 steps a second. 200M steps took a bit under an hour, 600M about 2 hours. Phase B needs
about 21 GB of card memory.

## Open questions

- The same recipe at 8 ticks a decision
- Muon from the first step with updates as large as Adam's
- The complete recipe in one run, and longer runs: the tests in the tables end at 200M to 600M steps
- What the optimistic critic adds

## Where the script differs from our trainer

- Other inputs, simpler starting positions, and rewritten helper rewards with the same weights. "Faster ball by a touch" pays every gain in speed; ours paid only above the best speed so far
- Actions that our trainer masks (for example a jump without a flip left, or boost without boost) stay allowed here. The impossible part has no effect, but the entropy reads higher:
  4.5 for a random bot instead of 4.0
- Adam starts anew at 50M for the policy too; ours kept the policy's state
- Old versions are drawn every round; ours every eighth round, with new ones first

## Method

One change at a time. The rule for keeping it is written down before the run, and failed ideas stay in the table. Outside bots for measuring: Nexto and Necto (from
[RLBotPack](https://github.com/RLBot/RLBotPack); not included here). `examples/gco/compare.py` plays two saves against each other in the same way.
