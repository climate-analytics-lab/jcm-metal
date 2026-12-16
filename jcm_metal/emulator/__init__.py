"""Run Metal compute kernels on a CPU.

GitHub's runners and most of our machines have no Apple GPU, so a kernel that
could only be run on a Mac would only be checked by hand. The Metal Shading
Language is C++ with a small library and a few extra keywords, so a kernel's
own source compiles as C++ against a header that supplies them
(``metal_shim.h``), and a loop over the thread grid then runs it.
:class:`Kernel` takes the place of ``mx.fast.metal_kernel``'s result.

What this checks is the kernel's arithmetic, indexing and synchronisation. What
it cannot check: the GPU's own rounding in ``exp`` or ``pow`` and its fast-math
reordering (a few float32 roundings), limits such as threadgroup memory, and
speed. Outputs start as NaN, so an element a kernel forgets to write shows up,
where on a GPU it would be whatever the buffer held.

Compiled kernels are cached by content in ``$JCM_METAL_EMULATOR_CACHE``
(default ``~/.cache/jcm-metal``). Needs ``g++`` with OpenMP.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

HERE = Path(__file__).parent
COMPILE = ("g++", "-std=c++17", "-O2", "-fopenmp", "-fPIC", "-shared", "-w",
           # The kernels ask for fused multiply-adds by name; the compiler must
           # not add its own.
           "-ffp-contract=off")

_TYPES = {
    mx.float32: ("float", np.float32), mx.int32: ("int", np.int32),
    mx.uint32: ("uint", np.uint32), mx.uint8: ("uchar", np.uint8),
    mx.uint16: ("ushort", np.uint16), mx.int64: ("int64_t", np.int64),
    mx.bool_: ("bool", np.bool_),
}

#: Grid attributes a kernel body may name, as C++ in terms of the loop indices.
_ATTRIBUTES = {
    "thread_position_in_grid": "uint3{gx*tx+lx, gy*ty+ly, gz*tz+lz}",
    "thread_position_in_threadgroup": "uint3{lx, ly, lz}",
    "threadgroup_position_in_grid": "uint3{gx, gy, gz}",
    "threads_per_threadgroup": "uint3{tx, ty, tz}",
    "threads_per_grid": "uint3{nx, ny, nz}",
}


def _cache_dir() -> Path:
    path = Path(os.environ.get("JCM_METAL_EMULATOR_CACHE")
                or Path.home() / ".cache" / "jcm-metal")
    path.mkdir(parents=True, exist_ok=True)
    return path


@functools.lru_cache(maxsize=None)
def _support() -> str:
    return "".join((HERE / name).read_text()
                   for name in ("metal_shim.h", "threadgroup.h"))


@functools.lru_cache(maxsize=None)
def _compile(source: str, name: str) -> Any:
    """Compile ``source`` once per content, across processes."""
    key = hashlib.sha256(
        "\0".join((source, _support(), *COMPILE)).encode()).hexdigest()[:24]
    library = _cache_dir() / f"{name}-{key}.so"
    if not library.exists():
        cpp = library.with_suffix(f".{os.getpid()}.cpp")
        partial = library.with_suffix(f".{os.getpid()}.tmp")
        cpp.write_text(source)
        done = subprocess.run([*COMPILE, f"-I{HERE}", str(cpp), "-o", str(partial)],
                              capture_output=True, text=True, check=False)
        if done.returncode:
            raise RuntimeError(f"Metal kernel {name!r} does not compile as C++ "
                               f"({cpp}):\n{done.stderr[:6000]}")
        cpp.unlink()
        os.replace(partial, library)
    return ctypes.CDLL(str(library))


def _pad(sizes: Sequence[int]) -> list[int]:
    return [int(s) for s in sizes] + [1] * (3 - len(sizes))


class Kernel:
    """A Metal kernel that runs on the CPU when called."""

    def __init__(self, name: str, input_names: Sequence[str],
                 output_names: Sequence[str], source: str, header: str = "",
                 ensure_row_contiguous: bool = True,
                 atomic_outputs: bool = False) -> None:
        if atomic_outputs:
            raise NotImplementedError("atomic outputs are not emulated")
        self.name = name
        self.input_names = tuple(input_names)
        self.output_names = tuple(output_names)
        self.source = source
        self.header = header
        # Comments may name an attribute or a barrier the code does not use.
        self._code = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
        self._synchronises = bool(re.search(
            r"\b(threadgroup_barrier|simd_sum)\b", self._code + header))

    def _uses(self, word: str) -> bool:
        return re.search(rf"\b{word}\b", self._code) is not None

    def _translate(self, inputs: Sequence[mx.array],
                   output_dtypes: Sequence[Any]) -> str:
        """Return the C++ for this kernel with inputs of these types and ranks."""
        parameters, arguments, shapes = [], [], []
        for slot, (name, array) in enumerate(zip(self.input_names, inputs)):
            ctype = _TYPES[array.dtype][0]
            # MLX passes a 0-d array by reference and any other by pointer.
            kind, deref = ("&", "*") if array.ndim == 0 else ("*", "")
            parameters.append(f"const {ctype} {kind}{name}")
            arguments.append(f"{deref}(const {ctype}*)buffers[{slot}]")
            if self._uses(f"{name}_shape"):
                shapes.append(f"static const int {name}_shape[] = "
                              f"{{{', '.join(map(str, array.shape)) or '0'}}};")
        for slot, (name, dtype) in enumerate(
                zip(self.output_names, output_dtypes), start=len(inputs)):
            ctype = _TYPES[dtype][0]
            parameters.append(f"{ctype} *{name}")
            arguments.append(f"({ctype}*)buffers[{slot}]")
        for name, expression in _ATTRIBUTES.items():
            if self._uses(name):
                parameters.append(f"uint3 {name}")
                arguments.append(expression)
        header = re.sub(r"#include[^\n]*|using namespace metal;", "", self.header)
        # On a pointer parameter ``threadgroup`` is an address space, which C++
        # does not have; on a variable it is storage (see metal_shim.h).
        strip = functools.partial(
            re.sub, r"([(,]\s*)threadgroup\s+((?:const\s+)?\w+\s*\*)", r"\1\2")
        return f"""#include "threadgroup.h"
namespace kernel {{
using namespace metal;
{' '.join(shapes)}
{strip(header)}
static void body({', '.join(parameters)}) {{
{strip(self.source)}
}}
static thread_local void** buffers;
static thread_local uint nx, ny, nz, tx, ty, tz, gx, gy, gz;
static thread_local uint wx, wy;  // this group's width and height
static void one_thread(uint i) {{
  uint lx = i % wx, ly = (i / wx) % wy, lz = i / (wx * wy);
  body({', '.join(arguments)});
}}
}}
extern "C" void run(void** buffers_, uint nx_, uint ny_, uint nz_,
                    uint tx_, uint ty_, uint tz_) {{
  using namespace kernel;
  long GX = (nx_ + tx_ - 1) / tx_, GY = (ny_ + ty_ - 1) / ty_,
       GZ = (nz_ + tz_ - 1) / tz_;
  #pragma omp parallel for collapse(3) schedule(static)
  for (long c = 0; c < GZ; ++c) for (long b = 0; b < GY; ++b)
  for (long a = 0; a < GX; ++a) {{
    buffers = buffers_; nx = nx_; ny = ny_; nz = nz_; tx = tx_; ty = ty_; tz = tz_;
    gx = a; gy = b; gz = c;
    // The last group along an axis is smaller when the grid does not divide.
    wx = std::min(tx, nx - gx * tx); wy = std::min(ty, ny - gy * ty);
    uint n = wx * wy * std::min(tz, nz - gz * tz);
    {'jcm_emu::run_group(n, one_thread);' if self._synchronises
     else 'for (uint i = 0; i < n; ++i) one_thread(i);'}
  }}
}}
"""

    def __call__(self, *, inputs: Sequence[Any], grid: Sequence[int],
                 threadgroup: Sequence[int], output_shapes: Sequence[Any],
                 output_dtypes: Sequence[Any], template: Any = None,
                 init_value: float | None = None, verbose: bool = False,
                 stream: Any = None) -> list[mx.array]:
        """Run the kernel; the arguments are the MLX kernel's."""
        if template:
            raise NotImplementedError("template arguments are not emulated")
        inputs = [a if isinstance(a, mx.array) else mx.array(a) for a in inputs]
        if len(inputs) != len(self.input_names):
            raise ValueError(f"{self.name}: {len(inputs)} inputs for "
                             f"{len(self.input_names)} names")
        mx.eval(*inputs)
        arrays = [np.ascontiguousarray(np.array(a, copy=False)) for a in inputs]
        for shape, dtype in zip(output_shapes, output_dtypes):
            fill = init_value
            if fill is None:
                fill = np.nan if dtype == mx.float32 else 0
            arrays.append(np.full(tuple(shape), fill, _TYPES[dtype][1]))
        library = _compile(self._translate(inputs, output_dtypes),
                           re.sub(r"\W", "_", self.name))
        pointers = (ctypes.c_void_p * len(arrays))(
            *(a.ctypes.data for a in arrays))
        library.run(pointers, *(ctypes.c_uint(v)
                                for v in _pad(grid) + _pad(threadgroup)))
        return [mx.array(a) for a in arrays[len(inputs):]]
