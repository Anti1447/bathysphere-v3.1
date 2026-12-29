# Modified from the original Bathysphere (2026-12), see CHANGES.md.
"""Python binding of the Bathysphere GPU simulator (ctypes, zero-copy torch tensors on the GPU)."""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass

import torch

BALL_W = 9
CAR_W = 32
PADS_W = 34
CTL_W = 8
N_PADS = 34

# Boost pad positions in the order the simulator reports them (Unreal units). Big pads first.
PAD_POSITIONS = torch.tensor([
    (-3584, 0, 73), (3584, 0, 73), (-3072, 4096, 73), (3072, 4096, 73), (-3072, -4096, 73), (3072, -4096, 73),
    (0, -4240, 70), (-1792, -4184, 70), (1792, -4184, 70), (-940, -3308, 70), (940, -3308, 70),
    (0, -2816, 70), (-3584, -2484, 70), (3584, -2484, 70), (-1788, -2300, 70), (1788, -2300, 70),
    (-2048, -1036, 70), (0, -1024, 70), (2048, -1036, 70), (-1024, 0, 70), (1024, 0, 70),
    (-2048, 1036, 70), (0, 1024, 70), (2048, 1036, 70), (-1788, 2300, 70), (1788, 2300, 70),
    (-3584, 2484, 70), (3584, 2484, 70), (0, 2816, 70), (-940, 3308, 70), (940, 3308, 70),
    (-1792, 4184, 70), (1792, 4184, 70), (0, 4240, 70)], dtype=torch.float32)


LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
_lib_path = os.path.join(LIB_DIR, "bathysphere_sim.dll" if sys.platform == "win32" else "libbathysphere_sim.so")


def set_library(path: str):
    """Load the simulator from another file (one library per process: call before the first Sim)."""
    global _lib_path
    path = os.path.abspath(path)
    if _lib is not None and path != _lib_path:
        raise RuntimeError(f"the simulator is already loaded from {_lib_path}")
    _lib_path = path


def _load_library() -> ctypes.CDLL:
    path = _lib_path
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - build the simulator first (build.ps1 / build.sh)")
    lib = ctypes.CDLL(path)
    vp, i32, u32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
    lib.bsim_last_error.restype = ctypes.c_char_p
    lib.bsim_version.restype = i32
    lib.bsim_arena_load.argtypes = [ctypes.c_char_p]
    lib.bsim_arena_load.restype = vp
    lib.bsim_arena_free.argtypes = [vp]
    lib.bsim_create.argtypes = [vp, i32, i32, i32, u32]
    lib.bsim_create.restype = vp
    lib.bsim_free.argtypes = [vp]
    lib.bsim_create_teams.argtypes = [vp, i32, i32, i32, i32, u32]
    lib.bsim_create_teams.restype = vp
    lib.bsim_state_width.argtypes = [i32]
    lib.bsim_state_width.restype = i32
    for fn in (lib.bsim_reset, lib.bsim_step, lib.bsim_export):
        fn.restype = i32
    lib.bsim_reset.argtypes = [vp, vp, vp]
    lib.bsim_step.argtypes = [vp, vp, vp, i32, vp, vp]
    lib.bsim_ball_pred.argtypes = [vp, vp, i32, vp]
    lib.bsim_ball_pred.restype = i32
    lib.bsim_export.argtypes = [vp, vp, vp]
    lib.bsim_set_state.argtypes = [vp, vp, vp, vp]
    lib.bsim_set_state.restype = i32
    lib.bsim_state_words.restype = i32
    lib.bsim_set_words.argtypes = [vp, vp, vp, vp]
    lib.bsim_set_words.restype = i32
    lib.bsim_get_words.argtypes = [vp, vp, vp]
    lib.bsim_get_words.restype = i32
    return lib


_lib: ctypes.CDLL | None = None
_arenas: dict[str, int] = {}


def _get_lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        _lib = _load_library()
    return _lib


def _check(ok: bool):
    if not ok:
        raise RuntimeError("bathysphere_sim: " + _get_lib().bsim_last_error().decode(errors="replace"))


def check_meshes(mesh_dir: str) -> str:
    path = os.path.abspath(mesh_dir)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"no folder with collision meshes at {path}")
    return path


def _arena(mesh_dir: str) -> int:
    """The arena (collision meshes on the GPU) is loaded once per process and shared by all Sim objects."""
    key = check_meshes(mesh_dir)
    if key not in _arenas:
        h = _get_lib().bsim_arena_load(key.encode())
        _check(h is not None)
        _arenas[key] = h
    return _arenas[key]


@dataclass
class State:
    """Views into the exported state tensor (Unreal units, seconds, radians). Shapes: [n_sims, ...]."""
    ball_pos: torch.Tensor      # [N, 3]
    ball_vel: torch.Tensor      # [N, 3]
    ball_ang: torch.Tensor      # [N, 3]
    car_pos: torch.Tensor       # [N, C, 3]
    car_vel: torch.Tensor       # [N, C, 3]
    car_ang: torch.Tensor       # [N, C, 3]
    car_forward: torch.Tensor   # [N, C, 3]
    car_up: torch.Tensor        # [N, C, 3]
    boost: torch.Tensor         # [N, C] 0..100
    on_ground: torch.Tensor     # [N, C] 0/1
    has_flip: torch.Tensor      # [N, C] 0/1 (flip or second jump available)
    is_demoed: torch.Tensor     # [N, C] 0/1
    team: torch.Tensor          # [N, C] 0 = blue, 1 = orange
    touched: torch.Tensor       # [N, C] 0/1, touched the ball during the last step
    supersonic: torch.Tensor    # [N, C] 0/1
    pads: torch.Tensor          # [N, 34] 1 = available, else 1 / (1 + seconds until it is back)
    air_time: torch.Tensor      # [N, C] seconds
    demo_count: torch.Tensor    # [N, C] demos inflicted since the last kickoff
    touch_age: torch.Tensor     # [N, C] ticks since this car last touched the ball, -1 = never
    flipping: torch.Tensor      # [N, C] 0/1
    wd_landings: torch.Tensor   # [N, C] landings out of a dodge (wavedashes) during the last step, seen at 120 Hz. GPU only, as the next three
    wd_tick: torch.Tensor       # [N, C] tick of the last such landing inside the step
    wd_value: torch.Tensor      # [N, C] speed it gained, 0 to 1 (500 uu/s), up to 1.4 when driving at the ball
    wd_aim: torch.Tensor        # [N, C] cosine between the car's velocity and the way to the ball, at least 0
    turtled: torch.Tensor       # [N, C] 0/1, lying on a surface that points up
    has_jumped: torch.Tensor    # [N, C] 0/1
    n_blue: int                 # cars [0, n_blue) are blue, the rest orange


def pack_states(ball_pos, ball_vel, ball_ang, car_pos, car_vel, car_ang, car_forward, car_up, boost, on_ground,
                has_jumped=None, has_flipped=None, air_time=None, air_time_since_jump=None) -> torch.Tensor:
    """The input of set_states: ball [n, 3] each, cars [n, n_cars, 3], the rest [n, n_cars]. Unreal units, radians, seconds, boost 0..100."""
    zero = torch.zeros_like(boost)
    last = [boost, on_ground, *(zero if x is None else x for x in (has_jumped, has_flipped, air_time, air_time_since_jump))]
    cars = torch.cat([car_pos, car_vel, car_ang, car_forward, car_up, torch.stack([x.float() for x in last], -1)], -1)
    return torch.cat([ball_pos, ball_vel, ball_ang, cars.flatten(1)], 1).float()


def make_sim(mesh_dir: str, n_sims: int, n_cars: int = 2, tick_skip: int = 8, seed: int = 0, device: str | torch.device = "cuda",
             n_blue: int | None = None):
    """Sim on the GPU, or the same interface on the processor for device="cpu"."""
    if torch.device(device).type == "cpu":
        from .cpu import CpuSim
        return CpuSim(mesh_dir, n_sims, n_cars, tick_skip, seed, device, n_blue)
    return Sim(mesh_dir, n_sims, n_cars, tick_skip, seed, device, n_blue)


class Sim:
    """A batch of independent Soccar matches on the GPU (Octane only).

    n_cars: 2 (1v1), 4 (2v2) or 6 (3v3). Cars [0, n_blue) are blue, the rest orange; n_blue defaults to n_cars/2.
    Uneven teams have 1 to 3 cars a side.
    One step = tick_skip physics ticks (120 Hz) with fixed controls. The game plays on after a goal: call reset(goal > 0).
    Controls per car: throttle, steer, pitch, yaw, roll, jump, boost, handbrake (jump/boost/handbrake > 0.5 = pressed).
    """

    def __init__(self, mesh_dir: str, n_sims: int, n_cars: int = 2, tick_skip: int = 8, seed: int = 0,
                 device: str | torch.device = "cuda", n_blue: int | None = None):
        self.lib = _get_lib()
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Sim runs on CUDA only")
        self.n_blue = n_cars // 2 if n_blue is None else n_blue
        with torch.cuda.device(self.device):
            self.handle = self.lib.bsim_create_teams(_arena(mesh_dir), n_sims, self.n_blue, n_cars - self.n_blue, tick_skip, seed & 0xFFFFFFFF)
        _check(self.handle is not None)
        self.n_sims, self.n_cars, self.tick_skip = n_sims, n_cars, tick_skip
        self.width = self.lib.bsim_state_width(n_cars)
        self.state = torch.zeros(n_sims, self.width, device=self.device)
        self.goal = torch.zeros(n_sims, dtype=torch.int32, device=self.device)
        self.controls = torch.zeros(n_sims, n_cars, CTL_W, device=self.device)
        self._mask = torch.zeros(n_sims, dtype=torch.uint8, device=self.device)
        self.late = torch.zeros(n_sims, n_cars, CTL_W, device=self.device)
        self._pred = torch.zeros(n_sims, 8, 6, device=self.device)
        self.export()

    def _stream(self):
        return ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)

    def reset(self, mask: torch.Tensor | None = None) -> State:
        """New random kickoff for all sims (mask=None) or for the sims where mask is True."""
        ptr = None
        if mask is not None:
            self._mask.copy_(mask.to(torch.uint8))
            ptr = ctypes.c_void_p(self._mask.data_ptr())
        _check(self.lib.bsim_reset(self.handle, ptr, self._stream()) == 0)
        return self.export()

    def set_states(self, mask: torch.Tensor, states: torch.Tensor) -> State:
        """Put the sims where mask is True into the given states [n_sims, 9 + 21 * n_cars] (see pack_states)."""
        mask, states = self._check_states(mask, states)
        self._mask.copy_(mask.to(torch.uint8))
        _check(self.lib.bsim_set_state(self.handle, ctypes.c_void_p(self._mask.data_ptr()), ctypes.c_void_p(states.data_ptr()), self._stream()) == 0)
        return self.export()

    def step(self, controls: torch.Tensor, late: torch.Tensor | None = None, switch_tick: int = 3) -> torch.Tensor:
        """controls: [n_sims, n_cars, 8]. Returns goal [n_sims] (0 none, 1 blue scored, 2 orange scored).
        With `late`, the ticks from switch_tick (0-based) to the end of the step run on `late` instead."""
        self.controls.copy_(controls)   # fixed buffers: the CUDA graph inside the library keeps their addresses
        self.late.copy_(controls if late is None else late)
        _check(self.lib.bsim_step(self.handle, ctypes.c_void_p(self.controls.data_ptr()), ctypes.c_void_p(self.late.data_ptr()), switch_tick,
                                  ctypes.c_void_p(self.goal.data_ptr()), self._stream()) == 0)
        return self.goal

    def ball_pred(self, advance: bool = True) -> torch.Tensor:
        """[n_sims, 8, 6] predicted ball pos and vel, 0.25 s apart up to 2 s ahead."""
        _check(self.lib.bsim_ball_pred(self.handle, ctypes.c_void_p(self._pred.data_ptr()), int(advance), self._stream()) == 0)
        return self._pred

    def export(self) -> State:
        _check(self.lib.bsim_export(self.handle, ctypes.c_void_p(self.state.data_ptr()), self._stream()) == 0)
        return self.view()

    def _check_states(self, mask, states):
        if mask.shape != (self.n_sims,) or states.shape != (self.n_sims, 9 + 21 * self.n_cars):
            raise ValueError(f"mask must be [{self.n_sims}] and states [{self.n_sims}, {9 + 21 * self.n_cars}]")
        return mask.to(self.device, torch.uint8).contiguous(), states.to(self.device, torch.float32).contiguous()

    def _check_words(self, words, source, width):
        source = torch.arange(self.n_sims, device=self.device) if source is None else source.to(self.device, torch.int64).contiguous()
        if words.dim() != 2 or words.shape[1] != width or words.dtype != torch.int32:
            raise ValueError(f"words must be int32 [rows, {width}]")
        if source.shape != (self.n_sims,) or int(source.min()) < 0 or int(source.max()) >= len(words):
            raise ValueError("source must hold one row number of words for every sim")
        return words.to(self.device).contiguous(), source

    def get_words(self) -> torch.Tensor:
        """The whole state of every sim [n_sims, words] (int32), more than export() shows: to save games or to copy them with set_words."""
        out = torch.zeros(self.n_sims, self.lib.bsim_state_words(), dtype=torch.int32, device=self.device)
        _check(self.lib.bsim_get_words(self.handle, ctypes.c_void_p(out.data_ptr()), self._stream()) == 0)
        return out

    def set_words(self, words: torch.Tensor, source: torch.Tensor | None = None) -> State:
        """Sim i becomes words[source[i]] (default: words[i]). One saved game into every sim: source = zeros."""
        words, source = self._check_words(words, source, self.lib.bsim_state_words())
        _check(self.lib.bsim_set_words(self.handle, ctypes.c_void_p(words.data_ptr()), ctypes.c_void_p(source.data_ptr()), self._stream()) == 0)
        torch.cuda.current_stream(self.device).synchronize()   # words may be a temporary copy
        return self.export()

    def view(self) -> State:
        return self.view_of(self.state)

    def view_of(self, s: torch.Tensor) -> State:
        n, c = self.n_sims, self.n_cars
        cars = s[:, BALL_W:BALL_W + c * CAR_W].view(n, c, CAR_W)
        return State(
            ball_pos=s[:, 0:3], ball_vel=s[:, 3:6], ball_ang=s[:, 6:9],
            car_pos=cars[..., 0:3], car_vel=cars[..., 3:6], car_ang=cars[..., 6:9],
            car_forward=cars[..., 9:12], car_up=cars[..., 12:15],
            boost=cars[..., 15], on_ground=cars[..., 16], has_flip=cars[..., 17], is_demoed=cars[..., 18],
            team=cars[..., 19], touched=cars[..., 20], supersonic=cars[..., 21],
            pads=s[:, BALL_W + c * CAR_W:],
            air_time=cars[..., 22], demo_count=cars[..., 23], touch_age=cars[..., 24], flipping=cars[..., 25],
            wd_landings=cars[..., 26], wd_tick=cars[..., 27], wd_value=cars[..., 28], wd_aim=cars[..., 29], turtled=cars[..., 30], has_jumped=cars[..., 31],
            n_blue=self.n_blue)

    def close(self):
        if getattr(self, "handle", None):
            self.lib.bsim_free(self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
