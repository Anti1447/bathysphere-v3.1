"""Goals and concedes only (GCO), 1v1, from random weights, self-play only: the recipe of docs/GCO_RESEARCH.md in one file.

    python examples/gco/train_gco.py --meshes path/to/collision_meshes --out runs/gco          # to 1B steps
    python examples/gco/train_gco.py --meshes ... --out runs/gco --resume runs/gco/latest.pt   # go on

A bot that starts at random almost never scores, so goals alone teach it nothing at first. Two phases:
  A, 0 to 50M steps: goals plus helper rewards, small fast rounds, Adam.
  B, from 50M: goals and concedes at +1 / -1. The helpers go on at 15% of their weight and fall to 0 at 400M: from there on GCO only. A new critic with
     a long horizon (its first 20M steps train it alone), rounds of 2M steps, Muon for the hidden layers, an optimistic critic, 18,432 games.
15% of the games are against old versions of the bot itself. No other bots are used.

One step = one decision of one car. Needs torch 2.9 or newer (torch.optim.Muon) and about 21 GB of card memory in phase B; with less, lower "sims" and
"minibatch" in PHASES (not the same recipe then).
"""
import argparse
import copy
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from bathysphere import LookupTableAction, make_sim, pack_states  # noqa: E402
from bathysphere.env import BACK_WALL_Y, DefaultObs  # noqa: E402

M = 1_000_000
SWITCH = 50 * M                  # phase A until here
FREEZE = 20 * M                  # phase B: the critic alone for so long
HELPERS = (0.15, 50 * M, 400 * M)   # share of the helpers in phase B, from, to 0
OLD_SHARE, OLD_EVERY, OLD_KEEP = 0.15, 25 * M, 32
OPTIMISM = 0.15
HALF_LIFE = {"A": -math.log(2) / (30 * math.log(0.995)), "B": 32.0}   # of a future reward, in seconds (gamma 0.995 and 0.99928 at 4 ticks a decision)
PHASES = {"A": dict(sims=1024, batch=200_000, minibatch=12_500, epochs=3, policy_lr=5e-4, critic_lr=5e-4, muon_scale=None, entropy=0.01, lam=0.95),
          "B": dict(sims=18432, batch=2_000_000, minibatch=25_000, epochs=1, policy_lr=1e-4, critic_lr=4e-4, muon_scale=2.0, entropy=0.004, lam=0.99)}


# ------------------------------------------------------------------------------------------------ what the bot sees
class Obs:
    """DefaultObs for 1v1, plus the ball and the other car as seen from the car, and where the ball will be in 0.25 to 2 s. [N * 2, size]"""

    def __init__(self, device):
        self.base = DefaultObs(max_team_size=1, device=device)
        self.size = self.base.size() + 12 + 24

    def __call__(self, s, prev_action, ahead):
        fwd, up = s.car_forward, s.car_up
        right = torch.linalg.cross(up, fwd)
        local = lambda v: torch.stack([(v * fwd).sum(-1), (v * right).sum(-1), (v * up).sum(-1)], -1) / 2300
        x = [local(s.ball_pos[:, None] - s.car_pos), local(s.ball_vel[:, None] - s.car_vel), local(s.car_pos.flip(1) - s.car_pos), local(s.car_vel.flip(1) - s.car_vel)]
        x += [local(ahead[:, k, None, :3] - s.car_pos) for k in range(8)]
        return torch.cat([self.base(s, prev_action), torch.cat(x, -1).flatten(0, 1)], -1)


# ------------------------------------------------------------------------------------------------ rewards of phase A
class Rewards:
    """[N, 2]. Written for this file after the list of our best run. `vs(x)`: mine minus the other car's. `gain(f)`: gamma x potential after - before, so
    going there and back pays nothing. Only touch and speed_to_ball are paid without a counterpart: they teach a random bot to go to the ball."""
    WEIGHTS = {"goal": 150.0, "touch": 15.0, "speed_to_ball": 3.0, "ball_to_goal": 75.0, "touch_accel": 10.0, "demo": 37.5, "ball_proximity": 4.0,
               "boost_pickup": 6.0, "aerial_touch": 120.0, "air_intercept": 75.0, "car_energy": 75.0}

    def __init__(self, n, tick_skip, device):
        self.w = dict(self.WEIGHTS)
        self.w["speed_to_ball"] *= tick_skip / 4               # paid per decision: the same per second at every tick skip
        self.pause = 0.4 * 120 / tick_skip                     # between two paid aerial touches, in decisions
        self.since = torch.full((n, 2), 1e6, device=device)
        self.side = torch.tensor([1.0, -1.0], device=device)

    def __call__(self, p, s, goal, gamma):
        vs = lambda x: x - x.flip(1)
        near = lambda q: torch.exp(-(q.ball_pos[:, None] - q.car_pos).norm(dim=-1) / 1400)
        alive = ((p.is_demoed + s.is_demoed) < 0.5).float()
        playing = (goal == 0).float()[:, None]
        touched, in_air = s.touched, 1 - s.on_ground
        hit = (s.ball_vel - p.ball_vel).norm(dim=-1)[:, None]

        def to_goal(q):
            d = lambda y: torch.stack([q.ball_pos[:, 0:1].expand(-1, 2), q.ball_pos[:, 1:2] - y, (q.ball_pos[:, 2:3] - 320).expand(-1, 2)], -1).norm(dim=-1)
            return 0.5 * (torch.exp(-d(6000 * self.side) / 2300) - torch.exp(-d(-6000 * self.side) / 2300))

        def energy(q):
            motion = (0.5 * q.car_vel.pow(2).sum(-1) + 650 * (q.car_pos[..., 2] - 17).clamp_min(0)) / (0.5 * 2300**2)
            return motion + ((0.01 * q.boost + 0.01).sqrt() - 0.1) / 0.905

        def intercept(q):
            return ((q.ball_pos[:, 2:3] - 300) / 1300).clamp(0, 1) * ((q.car_pos[..., 2] - 17) / 500).clamp(0, 1) * near(q)

        gain = lambda f: gamma * f(s) - f(p)
        to_ball = F.normalize(s.ball_pos[:, None] - s.car_pos, dim=-1)
        height = torch.minimum(((s.ball_pos[:, 2:3] - 150) / 1300).clamp(0, 1), (s.air_time / 1.75).clamp_max(1))
        self.since += 1
        aerial = touched * in_air * (self.since > self.pause) * height * (hit / 500).clamp_max(1)
        self.since[aerial > 0] = 0
        x = {"goal": torch.where((goal == 1)[:, None], self.side, torch.where((goal == 2)[:, None], -self.side, 0.0)),
             "touch": touched,
             "speed_to_ball": (s.car_vel * to_ball).sum(-1) / 2300,
             "ball_to_goal": gain(to_goal),
             "touch_accel": vs(touched * ((s.ball_vel.norm(dim=-1) - p.ball_vel.norm(dim=-1)) / 3000).clamp(0, 1)[:, None]),
             "demo": vs((s.demo_count > p.demo_count).float()),
             "ball_proximity": vs(gain(near) * alive),
             "boost_pickup": vs(((s.boost / 100).sqrt() - (p.boost / 100).sqrt()).clamp_min(0) * alive),
             "aerial_touch": vs(aerial),
             "air_intercept": vs(gain(intercept) * alive),
             "car_energy": vs((gamma * energy(s) * playing - energy(p)) * alive)}
        return x["goal"], sum(self.w[k] / 150 * v for k, v in x.items() if k != "goal")   # in goals


# ------------------------------------------------------------------------------------------------ where games start
def starts(n, steps, device):
    """-> n states [n, 9 + 42], and the share of the starts that are kickoffs instead. Near-goal starts are half of all at first and 10% from 600M steps on."""
    f = min(steps / (600 * M), 1.0)
    mix = lambda a, b: a + (b - a) * f
    kickoff, goal, close, anywhere, air = mix(0.10, 0.30), mix(0.50, 0.10), mix(0.15, 0.20), mix(0.10, 0.25), 0.15
    kind = torch.multinomial(torch.tensor([goal, close, anywhere, air], device=device), n, replacement=True)[:, None]
    u = lambda lo, hi, *k: torch.rand(n, *k, device=device) * (hi - lo) + lo
    pick = lambda *v: torch.where(kind == 0, v[0], torch.where(kind == 1, v[1], torch.where(kind == 2, v[2], v[3])))
    side = torch.where(torch.rand(n, 1, device=device) < 0.5, 1.0, -1.0)          # whose goal is near
    x = pick(u(-2500, 2500, 1), u(-2800, 2800, 1), u(-3300, 3300, 1), u(-2600, 2600, 1))
    y = pick(side * u(2800, 4700, 1), u(-3800, 3800, 1), u(-4300, 4300, 1), u(-3400, 3400, 1))
    z = pick(u(93, 700, 1), torch.full_like(x, 93), u(93, 1400, 1), u(900, 1500, 1))
    ball = torch.cat([x, y, z], 1)
    aim = F.normalize(torch.cat([u(-800, 800, 1), side * 5120, u(100, 600, 1)], 1) - ball, dim=1) * u(0, 2000, 1)
    vel = pick(aim, torch.zeros_like(ball), u(-1200, 1200, 3), u(-150, 150, 3))
    # both cars on the ground around the ball, looking at it roughly; at the near goal the defender stands on its line half of the time
    turn, far = u(-math.pi, math.pi, 2), torch.where(kind == 1, u(600, 900, 2), torch.where(kind == 3, u(1500, 3000, 2), u(700, 3500, 2)))
    pos = torch.stack([ball[:, 0:1] + far * turn.cos(), ball[:, 1:2] + far * turn.sin(), torch.full_like(far, 17)], -1)
    keeper = (kind == 0) & (torch.rand(n, 2, device=device) < 0.5) & (torch.tensor([-1.0, 1.0], device=device) == side)
    pos = torch.where(keeper[..., None], torch.stack([u(-700, 700, 2), (side * 4800).expand(-1, 2), torch.full_like(far, 17)], -1), pos)
    pos[..., 0].clamp_(-3700, 3700); pos[..., 1].clamp_(-4800, 4800)
    pos[..., :2] *= (7400 / pos[..., :2].abs().sum(-1, keepdim=True)).clamp_max(1)      # out of the corners
    yaw = torch.atan2(ball[:, 1:2] - pos[..., 1], ball[:, 0:1] - pos[..., 0]) + torch.where(kind == 2, u(-math.pi, math.pi, 2), u(-0.4, 0.4, 2))
    fwd = torch.stack([yaw.cos(), yaw.sin(), torch.zeros_like(yaw)], -1)
    up = torch.zeros_like(fwd); up[..., 2] = 1
    speed = u(0, 1500, 2, 1)
    # in the air: one car (sometimes both) already flies at the ball
    flies = (kind == 3) & (torch.rand(n, 2, device=device) < 0.7)
    a, d = u(-math.pi, math.pi, 2), u(350, 750, 2)
    sky = torch.stack([ball[:, 0:1] + d * a.cos(), ball[:, 1:2] + d * a.sin(), (ball[:, 2:3] - u(400, 900, 2)).clamp_min(250)], -1)
    sky_fwd = F.normalize(ball[:, None] - sky, dim=-1)
    sky_up = F.normalize(up - sky_fwd[..., 2:3] * sky_fwd, dim=-1)
    w = flies[..., None]
    pos, fwd, up, speed = torch.where(w, sky, pos), torch.where(w, sky_fwd, fwd), torch.where(w, sky_up, up), torch.where(w, u(700, 1400, 2, 1), speed)
    boost = torch.where(kind == 3, u(45, 100, 2), u(0, 100, 2))
    return pack_states(ball, vel, torch.zeros_like(ball), pos, fwd * speed, torch.zeros_like(pos), fwd, up, boost, ~flies), kickoff


# ------------------------------------------------------------------------------------------------ games
class Games:
    def __init__(self, meshes, n, tick_skip, seed, device):
        self.sim = make_sim(meshes, n, 2, tick_skip, seed, device)
        self.n, self.device, self.per_second = n, device, 120 / tick_skip
        self.actions, self.builder, self.rewards = LookupTableAction(device), Obs(device), Rewards(n, tick_skip, device)
        self.prev = torch.zeros(n, 2, 8, device=device)
        self.age, self.quiet = (torch.zeros(n, dtype=torch.int32, device=device) for _ in range(2))
        self.bank, self.kickoffs = None, 1.0

    def new_bank(self, steps):
        self.bank, self.kickoffs = starts(4 * 12288 if self.n > 4096 else 4 * 2048, steps, self.device)

    def _begin(self, done):
        self.sim.reset(done)
        placed = done & (torch.rand(self.n, device=self.device) >= self.kickoffs)
        s = self.sim.set_states(placed, self.bank[torch.randint(len(self.bank), (self.n,), device=self.device)])
        for x in (self.prev, self.age, self.quiet):
            x[done] = 0
        self.rewards.since[done] = 1e6
        self.before = self.sim.state.clone()
        return self.builder(s, self.prev, self.sim.ball_pred(True))

    def reset(self):
        return self._begin(torch.ones(self.n, dtype=torch.bool, device=self.device))

    def step(self, a, gamma):
        """a [2 n] -> next obs; goal reward and helpers [2 n]; goal [n]; done [2 n]; (cars, their last obs) of games that ran out of time"""
        ctl = self.actions(a).view(self.n, 2, 8)
        goal = self.sim.step(ctl).clone()
        s = self.sim.export()
        r, helpers = self.rewards(self.sim.view_of(self.before), s, goal, gamma)
        touches = s.touched.sum()
        self.prev.copy_(ctl)
        self.age += 1
        self.quiet = torch.where(s.touched.any(1), 0, self.quiet + 1)
        over = ((self.age >= 300 * self.per_second) | (self.quiet >= 20 * self.per_second)) & (goal == 0)   # 5 minutes, or 20 s without a touch
        cars = over.repeat_interleave(2).nonzero().squeeze(1)
        last = self.builder(s, self.prev, self.sim.ball_pred(True))[cars] if len(cars) else None
        done = (goal > 0) | over
        obs = self._begin(done)
        return obs, r.flatten(), helpers.flatten(), goal, done.repeat_interleave(2).float(), (cars, last), touches


# ------------------------------------------------------------------------------------------------ networks
class Stack(nn.Module):
    """Linear, LayerNorm, GELU per layer; the second and third layer form a residual block"""

    def __init__(self, n_in, widths):
        super().__init__()
        self.lin = nn.ModuleList(nn.Linear(a, b) for a, b in zip([n_in, *widths], widths))
        self.norm = nn.ModuleList(nn.LayerNorm(w) for w in widths)
        self.skip = len(widths) >= 3 and widths[0] == widths[2]

    def forward(self, x):
        for i, (lin, norm) in enumerate(zip(self.lin, self.norm)):
            if i == 1:
                kept = x
            x = norm(lin(x))
            x = F.gelu(x + kept if self.skip and i == 2 else x)
        return x


class Net(nn.Module):
    """Policy and critic share no layer. "wide" (6 x 1280, critic 2 x 1536 + 4 x 2048) is what the results were made with; "small" is for a first try."""
    SIZES = {"wide": ((1280,) * 6, (1536, 1536, 2048, 2048, 2048, 2048)), "small": ((512,) * 3, (512,) * 3)}

    def __init__(self, n_in, n_act, size, device):
        super().__init__()
        pi, vf = self.SIZES[size]
        self.pi, self.pi_out = Stack(n_in, pi), nn.Linear(pi[-1], n_act)
        self.vf, self.vf_out = Stack(n_in, vf), nn.Linear(vf[-1], 1)
        with torch.no_grad():
            self.pi_out.weight.mul_(0.01); self.pi_out.bias.zero_()              # near-uniform play at first
        self.to(device)
        self.kind = "cuda" if str(device).startswith("cuda") else "cpu"

    def half(self):
        return torch.autocast(self.kind, torch.bfloat16, enabled=self.kind == "cuda")

    def logp(self, obs):
        with self.half():
            h = self.pi(obs)
        return F.log_softmax(self.pi_out(h.float()), -1)

    def act(self, obs):
        lp = self.logp(obs)
        a = torch.multinomial(lp.exp(), 1)
        return a.squeeze(1), lp.gather(1, a).squeeze(1)

    def value(self, obs, hidden=False):
        with self.half():
            h = self.vf(obs)
        v = self.vf_out(h.float()).squeeze(-1)
        return (v, h) if hidden else v

    def hidden_matrices(self):
        """Weights between two hidden layers: Muon's part."""
        return [m.weight for s in (self.pi, self.vf) for m in s.lin[1:]]


class Optimizer:
    """Adam; with muon_scale: Muon for the hidden matrices, at that many times Adam's rate."""

    def __init__(self, net, c):
        muon = {id(p) for p in net.hidden_matrices()} if c["muon_scale"] else set()
        parts = ((net.pi, net.pi_out), c["policy_lr"]), ((net.vf, net.vf_out), c["critic_lr"])
        group = lambda want, scale: [dict(params=[p for m in ms for p in m.parameters() if (id(p) in muon) == want], lr=lr * scale) for ms, lr in parts]
        self.opts = [torch.optim.Adam(group(False, 1.0), eps=1e-5)]
        if muon:   # match_rms_adamw: a step of about the size Adam's has at the same rate
            self.opts.append(torch.optim.Muon(group(True, c["muon_scale"]), momentum=0.95, nesterov=True, weight_decay=0.0, adjust_lr_fn="match_rms_adamw"))

    def zero_grad(self):
        for o in self.opts:
            o.zero_grad(set_to_none=True)

    def step(self):
        for o in self.opts:
            o.step()

    def state_dict(self):
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, d):
        for o, x in zip(self.opts, d):
            o.load_state_dict(x)


class Optimism:
    """Two extra critics on the critic's last hidden layer learn what is possible here on a good day (expectile 0.75; the smaller of the two counts, so that
    one critic's fantasy is not enough). H = how much more than the expected value that is. gamma H(next) - H(now) is added to the advantages at 15% of
    their size: the bot is drawn to situations with room to grow. As a potential it does not change which play is best."""

    def __init__(self, width, lr, device):
        body = lambda: nn.Sequential(nn.Linear(width, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 1))
        self.heads = nn.ModuleList([body(), body()]).to(device)
        for h in self.heads:
            with torch.no_grad():
                h[-1].weight.mul_(0.01); h[-1].bias.mul_(0.01)
        self.opt = torch.optim.Adam(self.heads.parameters(), lr=lr, eps=1e-5)

    def low(self, h):
        return torch.minimum(*(f(h.float()).squeeze(-1) for f in self.heads))

    def learn(self, h, y, minibatch):
        for idx in torch.randperm(len(y), device=y.device).split(minibatch):
            x, t = h[idx].float(), y[idx]
            loss = 0
            for f in self.heads:
                u = f(x).squeeze(-1)
                loss = loss + ((0.75 - (t < u).float()).abs() * (t - u) ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            for f in self.heads:
                nn.utils.clip_grad_norm_(f.parameters(), 0.5)
            self.opt.step()


# ------------------------------------------------------------------------------------------------ old versions
class OldVersions:
    """A frozen copy of the policy every 25M steps, the newest 32. Those that beat the bot more often play more often."""
    GROUPS = 4

    def __init__(self):
        self.pool = []          # [policy net, won, lost] from the learner's view

    def add(self, net):
        old = copy.deepcopy(net).eval().requires_grad_(False)
        old.vf = old.vf_out = None
        self.pool = (self.pool + [[old, 0.0, 0.0]])[-OLD_KEEP:]

    def draw(self):
        w = torch.tensor([(1 - (won + 4) / (won + lost + 8)) ** 2 + 0.05 for _, won, lost in self.pool])
        self.now = [self.pool[i] for i in torch.multinomial(w, self.GROUPS, replacement=True)]

    def note(self, k, won, lost):
        fade = math.exp(-(won + lost) / 128)
        self.now[k][1:] = [self.now[k][1] * fade + won, self.now[k][2] * fade + lost]


# ------------------------------------------------------------------------------------------------ training
class Trainer:
    def __init__(self, a):
        self.a, self.device, self.steps, self.old = a, a.device, 0, OldVersions()
        torch.manual_seed(a.seed)
        self.phase = None
        self.enter("A")
        self.next_old = OLD_EVERY

    def enter(self, phase, c=None):
        """New games and optimizer; in phase B also a new critic, because it now has to predict something else."""
        a, first = self.a, self.phase is None
        self.phase, self.c = phase, c or dict(PHASES[phase])
        if a.sims:
            self.c["sims"] = a.sims
        if a.batch:
            self.c.update(batch=a.batch, minibatch=max(a.batch // (80 if phase == "B" else 16), 1))
        self.gamma = 0.5 ** (a.tick_skip / 120 / HALF_LIFE[phase])
        if not first:
            self.games.sim.close()
        self.games = Games(a.meshes, self.c["sims"], a.tick_skip, a.seed, self.device)
        new = Net(self.games.builder.size, self.games.actions.n, a.net, self.device)
        if not first:
            new.pi, new.pi_out = self.net.pi, self.net.pi_out
        self.net, self.opt = new, Optimizer(new, self.c)
        self.hope = Optimism(new.vf_out.in_features, self.c["critic_lr"], self.device) if phase == "B" else None
        self.since = self.steps
        n = self.c["sims"]
        self.games.new_bank(self.steps)
        self.obs = self.games.reset()
        self.ret, self.sq, self.count = torch.zeros(2 * n, device=self.device), 0.0, 0
        # the last 15% of the games: car 0 of every other game, else car 1, is an old version
        first_old, g = n - 2 * round(n * OLD_SHARE / 2), torch.arange(n, device=self.device)
        self.theirs = torch.zeros(n, 2, dtype=torch.bool, device=self.device)
        self.theirs[g, 1 - g % 2] = g >= first_old
        self.group = torch.where(g >= first_old, (g // 2) % OldVersions.GROUPS, -1)

    def helper_share(self):
        if self.phase == "A":
            return 1.0
        share, start, end = HELPERS
        return share * min(1.0, max(0.0, (end - self.steps) / (end - start)))

    @torch.no_grad()
    def collect(self):
        net, g, c, dev = self.net, self.gamma, self.c, self.device
        theirs = self.theirs.flatten() & bool(self.old.pool)
        mine = (~theirs).nonzero().squeeze(1)
        A, T, share = len(mine), -(-c["batch"] // len(mine)), self.helper_share()
        if self.old.pool:
            self.old.draw()
            rows = [(theirs & (self.group == k).repeat_interleave(2)).nonzero().squeeze(1) for k in range(OldVersions.GROUPS)]
        self.games.new_bank(self.steps)
        col = torch.full((2 * c["sims"],), -1, device=dev); col[mine] = torch.arange(A, device=dev)
        b = dict(obs=torch.empty(T, A, self.obs.shape[1], device=dev), act=torch.empty(T, A, dtype=torch.long, device=dev),
                 **{k: torch.zeros(T, A, device=dev) for k in ("logp", "rew", "done", "boot")}, val=torch.empty(T + 1, A, device=dev))
        if self.hope:                                             # the extra critics learn from every 4th decision
            b["low"], b["h"], b["off"] = torch.empty(T + 1, A, device=dev), [], int(torch.randint(min(4, T), ()))
        goals = torch.zeros(OldVersions.GROUPS + 1, 2, device=dev); touches = torch.zeros((), device=dev)

        def value(t, obs):
            v, h = net.value(obs, hidden=True)
            b["val"][t] = v
            if self.hope:
                b["low"][t] = self.hope.low(h)
                if t < T and t % 4 == b["off"]:
                    b["h"].append(h)

        for t in range(T):
            a, lp = net.act(self.obs)
            if self.old.pool:
                for (old, *_), r in zip(self.old.now, rows):
                    if len(r):
                        a[r] = old.act(self.obs[r])[0]
            o = self.obs[mine]
            b["obs"][t], b["act"][t], b["logp"][t] = o, a[mine], lp[mine]
            value(t, o)
            self.obs, r, helpers, goal, done, (cars, last), touch = self.games.step(a, g)
            r = r + share * helpers
            if len(cars):                                         # out of time is not the end of the game: the critic says what would have followed
                k = col[cars]
                b["boot"][t, k[k >= 0]] = g * net.value(last[k >= 0])
            b["rew"][t], b["done"][t] = r[mine], done[mine]
            self.ret = self.ret * g + r
            self.sq += self.ret[mine].pow(2).sum(); self.count += A
            self.ret *= 1 - done
            touches += touch
            for side in (0, 1):                                   # goals of the learner / against it, per group (the last row: self-play)
                hit = goal == side + 1
                goals.index_put_((self.group[hit], self.theirs[hit][:, side].long()), torch.ones(int(hit.sum()), device=dev), accumulate=True)
        value(T, self.obs[mine])
        b["rew"] = b["rew"] / (self.sq / self.count).sqrt().clamp_min(0.05) + b["boot"]
        goals = goals.tolist()
        if self.old.pool:
            for k in range(OldVersions.GROUPS):
                self.old.note(k, *goals[k])
        minutes = T * 2 * c["sims"] / self.games.per_second / 60
        return b, dict(goals=int(sum(map(sum, goals))), touches=float(touches) / minutes, old=[int(sum(x[i] for x in goals[:-1])) if self.old.pool else 0 for i in (0, 1)])

    def update(self, b):
        c, g, net = self.c, self.gamma, self.net
        v, keep = b["val"], 1 - b["done"]
        adv, run = torch.empty_like(b["rew"]), 0
        for t in reversed(range(len(adv))):
            run = b["rew"][t] + g * v[t + 1] * keep[t] - v[t] + g * c["lam"] * keep[t] * run
            adv[t] = run
        ret = (adv + v[:-1]).flatten()
        ev = 1 - ((ret - v[:-1].flatten()).var() / ret.var().clamp_min(1e-12)).item()
        adv = (adv.flatten() - adv.mean()) / (adv.std() + 1e-8)
        frozen = self.phase == "B" and self.steps - self.since < FREEZE
        room = 0.0
        if self.hope:
            h = (b["low"] - v).clamp_min(0)
            pull = (g * keep * h[1:] - h[:-1]).flatten()
            y = b["rew"] + g * keep * b["low"][1:]
            limit = 2 * torch.quantile(ret[torch.randint(len(ret), (100_000,), device=ret.device)].abs(), 0.99)
            self.hope.learn(torch.cat(b.pop("h")), y[b["off"]::4].flatten().clamp(-limit, limit), max(c["minibatch"] // 4, 1))
            if not frozen:
                adv = adv + ((pull - pull.mean()) * (OPTIMISM / pull.std().clamp_min(0.002))).clamp(-5 * OPTIMISM, 5 * OPTIMISM)
            room = h.mean().item()
        obs, act, old_lp = b["obs"].flatten(0, 1), b["act"].flatten(), b["logp"].flatten()
        info, k = torch.zeros(4, device=ret.device), 0
        for _ in range(c["epochs"]):
            for idx in torch.randperm(len(ret), device=ret.device).split(c["minibatch"]):
                o = obs[idx]
                loss = value_loss = F.mse_loss(net.value(o), ret[idx])
                entropy = moved = clipped = torch.zeros((), device=ret.device)
                if not frozen:
                    lp = net.logp(o)
                    entropy = -(lp.exp() * lp).sum(-1).mean()
                    d = lp.gather(1, act[idx, None]).squeeze(1) - old_lp[idx]
                    ratio = d.exp()
                    loss = loss - torch.min(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]).mean() - c["entropy"] * entropy
                    moved, clipped = (ratio - 1 - d).mean(), ((ratio - 1).abs() > 0.2).float().mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*net.vf.parameters(), *net.vf_out.parameters()], 0.5)
                if not frozen:
                    nn.utils.clip_grad_norm_([*net.pi.parameters(), *net.pi_out.parameters()], 0.5)
                self.opt.step()
                info += torch.stack([value_loss.detach(), entropy.detach(), moved.detach(), clipped]); k += 1
        out = dict(zip(("vloss", "ent", "kl", "clip"), (info / k).tolist()), ev=ev, room=room, frozen=frozen)
        if not math.isfinite(out["vloss"]):
            raise FloatingPointError("the value loss is not a finite number")
        return out

    def round(self):
        if self.phase == "A" and self.steps >= self.a.switch:
            self.enter("B")
        t = time.perf_counter()
        b, s = self.collect()
        n = b["act"].numel()
        s.update(self.update(b))
        self.steps += n
        if self.steps >= self.next_old:
            self.old.add(self.net)
            self.next_old = (self.steps // OLD_EVERY + 1) * OLD_EVERY
        return dict(s, sps=n / (time.perf_counter() - t))

    def save(self, path):
        d = dict(net=self.net.state_dict(), opt=self.opt.state_dict(), steps=self.steps, phase=self.phase, since=self.since, settings=self.c, size=self.a.net,
                 tick_skip=self.a.tick_skip, scale=(float(self.sq), self.count), hope=(self.hope.heads.state_dict(), self.hope.opt.state_dict()) if self.hope else None,
                 old=[(o.state_dict(), w, l) for o, w, l in self.old.pool], next_old=self.next_old)
        torch.save(d, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load(self, path):
        d = torch.load(path, map_location=self.device, weights_only=True)
        assert (d["size"], d["tick_skip"]) == (self.a.net, self.a.tick_skip), "saved with another --net or --tick-skip"
        self.steps = d["steps"]
        if d["phase"] == "B":
            self.enter("B")
        self.net.load_state_dict(d["net"]); self.opt.load_state_dict(d["opt"])
        self.since, self.next_old, (self.sq, self.count) = d["since"], d["next_old"], d["scale"]
        if self.hope:
            self.hope.heads.load_state_dict(d["hope"][0]); self.hope.opt.load_state_dict(d["hope"][1])
        for state, w, l in d["old"]:
            self.old.add(self.net)
            self.old.pool[-1][0].load_state_dict(state)
            self.old.pool[-1][1:] = [w, l]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meshes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--resume")
    p.add_argument("--steps", type=float, default=1e9)
    p.add_argument("--tick-skip", type=int, default=4, help="physics ticks per decision; gamma follows")
    p.add_argument("--net", choices=Net.SIZES, default="wide")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-every", type=float, default=50e6)
    p.add_argument("--sims", type=int, help="for tests: games, in both phases")
    p.add_argument("--batch", type=int, help="for tests: steps a round, in both phases")
    p.add_argument("--switch", type=float, default=SWITCH, help="for tests: end of phase A")
    a = p.parse_args()
    torch.set_float32_matmul_precision("high")
    os.makedirs(a.out, exist_ok=True)
    t = Trainer(a)
    if a.resume:
        t.load(a.resume)
    count = lambda *ms: sum(p.numel() for m in ms for p in m.parameters()) / 1e6
    print(f"policy {count(t.net.pi, t.net.pi_out):.1f}M weights, critic {count(t.net.vf, t.net.vf_out):.1f}M, {t.games.builder.size} inputs, {t.games.actions.n} actions", flush=True)
    kept = t.steps // a.save_every
    while t.steps < a.steps:
        s = t.round()
        print(f"{t.phase} {t.steps:>13,}  {s['sps']:>8,.0f}/s  goals {s['goals']:5d}  touches/min {s['touches']:5.1f}  entropy {s['ent']:.2f}  kl {s['kl']:.4f}  clip {s['clip']:.3f}  "
              f"critic {s['ev']:+.2f}  vs old {s['old'][0]}-{s['old'][1]}  helpers {t.helper_share():.3f}" + (f"  room {s['room']:.3f}" if t.hope else "") + ("  (critic only)" if s["frozen"] else ""), flush=True)
        if t.steps // a.save_every > kept:
            kept = t.steps // a.save_every
            t.save(f"{a.out}/save_{t.steps // M}M.pt"); t.save(f"{a.out}/latest.pt")
    t.save(f"{a.out}/latest.pt")


if __name__ == "__main__":
    main()
