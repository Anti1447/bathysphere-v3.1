"""The simulator on the processor: the same code as the GPU kernels, built by build_cpu.sh. Same interface as Sim, tensors on the CPU."""
from __future__ import annotations

import ctypes
import os

import torch

from .sim import BALL_W, CAR_W, CTL_W, LIB_DIR, PADS_W, Sim, State, check_meshes

_lib = _meshes = None


def _p(t: torch.Tensor):
    return ctypes.c_void_p(t.data_ptr())


def _load(mesh_dir: str):
    """One arena per process."""
    global _lib, _meshes
    mesh_dir = check_meshes(mesh_dir)
    if _lib is None:
        path = os.path.join(LIB_DIR, "libbathysphere_cpu.so")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found - run build_cpu.sh first")
        lib = ctypes.CDLL(path)
        if lib.cpu_init(mesh_dir.encode()) != 0:
            raise RuntimeError(f"could not load collision meshes from {mesh_dir}")
        _lib, _meshes = lib, mesh_dir
    if mesh_dir != _meshes:
        raise ValueError(f"this process already uses the meshes in {_meshes}")
    return _lib


class CpuSim(Sim):
    def __init__(self, mesh_dir: str, n_sims: int, n_cars: int = 2, tick_skip: int = 8, seed: int = 0, device="cpu", n_blue: int | None = None):
        self.lib = _load(mesh_dir)
        self.device = torch.device("cpu")
        self.n_blue = n_cars // 2 if n_blue is None else n_blue
        if not (1 <= self.n_blue <= 3 and 1 <= n_cars - self.n_blue <= 3):
            raise ValueError("team sizes must be 1, 2 or 3")
        self.n_sims, self.n_cars, self.tick_skip, self.seed = n_sims, n_cars, tick_skip, seed
        self.width = BALL_W + n_cars * CAR_W + PADS_W
        self.state = torch.zeros(n_sims, self.width)
        self.goal = torch.zeros(n_sims, dtype=torch.int32)
        self.words = torch.zeros(n_sims, self.lib.cpu_words(), dtype=torch.int32)
        self.touched = torch.zeros(n_sims, dtype=torch.int32)
        self._kickoff(None, 1)
        self.export()

    def _seed(self) -> ctypes.c_uint:
        self.seed += 1
        return ctypes.c_uint(self.seed * 1000003 & 0xFFFFFFFF)

    def _kickoff(self, mask, fresh):
        self.lib.cpu_kickoff(_p(self.words), self.n_sims, self.n_cars, self.n_blue, None if mask is None else _p(mask), self._seed(), fresh)

    def reset(self, mask: torch.Tensor | None = None) -> State:
        mask = None if mask is None else mask.to(torch.uint8).contiguous()
        self._kickoff(mask, 0)
        self.touched[:] = 0 if mask is None else torch.where(mask > 0, 0, self.touched)
        return self.export()

    def set_states(self, mask: torch.Tensor, states: torch.Tensor) -> State:
        mask, states = self._check_states(mask, states)
        self.lib.cpu_set_state(_p(self.words), self.n_sims, self.n_cars, self.n_blue, _p(mask), _p(states), self._seed())
        self.touched[:] = torch.where(mask > 0, 0, self.touched)
        return self.export()

    def step(self, controls: torch.Tensor, late: torch.Tensor | None = None, switch_tick: int = 3) -> torch.Tensor:
        shape = (self.n_sims, self.n_cars, CTL_W)
        controls = controls.float().expand(shape).contiguous()
        late = controls if late is None else late.float().expand(shape).contiguous()
        self.lib.cpu_step(_p(self.words), self.n_sims, _p(controls), _p(late), switch_tick, self.tick_skip, _p(self.goal), _p(self.touched))
        return self.goal

    def ball_pred(self, advance: bool = True) -> torch.Tensor:
        out = torch.zeros(self.n_sims, 8, 6)
        self.lib.cpu_ball_pred(_p(self.words), self.n_sims, _p(out))
        return out

    def export(self) -> State:
        self.lib.cpu_export(_p(self.words), self.n_sims, _p(self.touched), _p(self.state))
        return self.view()

    def get_words(self) -> torch.Tensor:
        return self.words.clone()

    def set_words(self, words: torch.Tensor, source: torch.Tensor | None = None) -> State:
        words, source = self._check_words(words, source, self.lib.cpu_words())
        self.words.copy_(words[source])
        self.touched.zero_()
        return self.export()

    def close(self):
        pass
