"""One step of the column physics, with mirrors on the GPU between JAX blocks.

The terms run in jcm's order. A term with a mirror in use
(:mod:`jcm_metal.mirrors`) runs as a Metal kernel; each run of terms without one
is compiled into a single JAX block. Step-start tracers and the running tracer
tendencies stay in MLX memory for the whole step, because stacking and unpacking
some thirty tracers around every kernel costs more than the kernels. A JAX block
gets only the tracers it reads, which its jaxpr tells
(:func:`_compile_pruned_runner`), and only those are copied.

Which diagnostics a kernel hands back as JAX arrays follows from which terms run
as JAX (:func:`_step_settings`), so taking one mirror out of use changes what its
neighbours hand over and nothing else.
"""

from __future__ import annotations

import functools
from typing import Any
import weakref

import jax
import jax.numpy as jnp
import numpy as np

from jcm.forcing import ForcingData
from jcm.physics.budget_gauge import CARRY_KEY as _BUDGET_CARRY_KEY, gauge_aerosol_budget
from jcm.physics_interface import (
    POST_PHYSICS_STATE_KEY,
    _NON_NEGATIVE_TRACERS,
    PhysicsState,
    PhysicsTendency,
)
from jcm.terrain import TerrainData

from jcm_metal import runtime
from jcm_metal.mirrors import REGISTRY, Selection, class_path
from jcm_metal.runtime import metal_kernel, mx, to_jax

#: jcm terms that run as JAX and read only the surface-level fields of these
#: diagnostics. Their kernels always hand those back, so such a reader does not
#: make them hand back the column fields too. This is knowledge about the terms'
#: code; ``Selection.complete`` vouches that the code is still the same.
_SURFACE_READERS = {
    "convection": (
        "jcm.physics.surface.slim.slim_term:SlimLand",
        "jcm.physics.surface.echam.surface_exchange_publisher:EchamSurfaceExchange",
    ),
    "vertical_diffusion": (
        "jcm.physics.surface.echam.surface_physics:EchamSurface",
        "jcm.physics.surface.echam.surface_exchange_publisher:EchamSurfaceExchange",
    ),
}

#: The per-cell fields of the activation kernel.
_ACTIVATION_CELLS = ("activated_cdnc", "activation_potential",
                     "activated_fraction", "_activation_updraft_mean")

_ENTRY_CACHE: dict[tuple, Any] = {}
_EXIT_CACHE: dict[tuple, Any] = {}
_MLX_KERN_CACHE: dict[tuple, Any] = {}
_BUDGET_SPEC_CACHE: dict[tuple[str, ...], tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]] = {}
_BUDGET_FINISH_CACHE: dict[tuple[tuple[str, ...], bool], Any] = {}

# Stage plans, split term states, compiled JAX blocks and step settings, per
# choice of mirrors. Their keys are term ids, which identify a term only while
# it lives; a selection lives as long as the physics that owns the terms, and
# the entries go with it.
_PER_SELECTION: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _scoped(selection: Selection, name: str) -> dict:
    """Return the cache called ``name`` of ``selection``, creating it if needed."""
    if selection.term_code is not None and name in ("block", "block_reads"):
        return selection.term_code.setdefault(name, {})
    return _PER_SELECTION.setdefault(selection, {}).setdefault(name, {})


_EXTRA_METAL_PREP_TRACERS: frozenset[str] = _NON_NEGATIVE_TRACERS | frozenset({
    "n2o_vmr",
    "cfc11_vmr",
    "cfc12_vmr",
    "o2_vmr",
})

_MLX_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def jax_to_mx(arr_j: Any) -> Any:
    """Zero-copy wrap a contiguous Unified-Memory ``jax.Array`` into MLX via DLPack."""
    a = np.array(arr_j, copy=False)
    if a.flags.c_contiguous and a.dtype in (np.float32, np.int32, np.uint8):
        return mx.from_dlpack(a)
    return mx.array(a)


def previous_physics_state(
    dyn_diag: dict[str, Any], mlx_ctx: dict[str, Any]
) -> dict[str, Any] | None:
    """Return the state the previous step's physics left, as JAX arrays.

    The run loop keeps that state on the GPU and fills its entry in the
    diagnostics only when a term without a mirror reads it there, so a kernel
    must not read the entry itself. Once there is a previous step, this makes
    the arrays from the GPU's copy. Before that the entry is as jcm made it.
    """
    entry = dyn_diag.get(POST_PHYSICS_STATE_KEY)
    if entry is None or not mlx_ctx.get("prev_post_valid"):
        return entry
    temperature = mlx_ctx.get("prev_post_temp_mx")
    rows = mlx_ctx.get("prev_x0_sync_mx")
    position = mlx_ctx.get("x0_pos_map") or {}
    names = ("specific_humidity", *entry["tracers"])
    if temperature is None or rows is None or not all(n in position for n in names):
        return entry

    def row(name):
        values = rows[position[name]]
        if name == "specific_humidity" or name in _NON_NEGATIVE_TRACERS:
            values = mx.maximum(values, 0.0)
        return to_jax(values)

    return {
        "temperature": to_jax(temperature),
        "specific_humidity": row("specific_humidity"),
        "tracers": {name: row(name) for name in entry["tracers"]},
        "valid": jnp.ones((), dtype=jnp.float32),
    }


def get_col_diag_mlx(
    mlx_ctx: dict[str, Any], dyn_diag: dict[str, Any], key: str
) -> Any:
    """Return cached MLX view of per-step column diagnostic ``dyn_diag[key]``."""
    cache = mlx_ctx.setdefault("_col_diag_mx", {})
    arr_j = dyn_diag[key]
    cached = cache.get(key)
    if cached is not None and cached[0] is arr_j:
        return cached[1]
    arr_mx = jax_to_mx(arr_j)
    cache[key] = (arr_j, arr_mx)
    return arr_mx


def gather_working_tracers_mlx(
    state_tr_mx: Any,
    acc_tr_mx: Any,
    idx_tuple: tuple[int, ...],
    dt_f: float,
    *,
    floor_zero: bool = True,
) -> Any:
    """Build ``(len(idx_tuple), nlev, ncols)`` working tracer stack in MLX."""
    _, nlev, ncols = state_tr_mx.shape
    ncell = nlev * ncols
    k_len = len(idx_tuple)
    key = ("gather_work_v2", idx_tuple, floor_zero)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        idx_c = "{" + ", ".join(str(i) for i in idx_tuple) + "}"
        expr = "max(v, 0.0f)" if floor_zero else "v"
        hdr = _MLX_HEADER + f"constant int IDX_MAP[{k_len}] = {idx_c};\n"
        src = f"""
            const int K_LEN = {k_len};
            uint tid = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            if (tid >= uint(K_LEN) * ncell) return;
            uint k = tid / ncell;
            uint c = tid % ncell;
            uint src = uint(IDX_MAP[k]) * ncell + c;
            float dt = dt_arr[0];
            float v = state_tr[src] + dt * acc_tr[src];
            out[tid] = {expr};
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = metal_kernel(
            name=f"mps_gather_work_v2_k{k_len}_f{int(floor_zero)}_{ktag}",
            input_names=["meta_i", "dt_arr", "state_tr", "acc_tr"],
            output_names=["out"],
            header=hdr,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    total = k_len * ncell
    gx = ((total + 255) // 256) * 256
    meta_i = mx.array([ncell], dtype=mx.int32)
    dt_arr = mx.array([float(dt_f)], dtype=mx.float32)
    (out_mx,) = kern(
        inputs=[meta_i, dt_arr, state_tr_mx, acc_tr_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_len, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return out_mx


def accum_tracer_dq_mlx(
    acc_tr_mx: Any,
    dq_mx: Any,
    idx_tuple: tuple[int, ...],
) -> Any:
    """Add ``dq_mx[pos]`` onto ``acc_tr_mx[idx_tuple[pos]]`` without atomics."""
    if not idx_tuple:
        return acc_tr_mx
    n_tr, nlev, ncols = acc_tr_mx.shape
    ncell = nlev * ncols
    key = ("accum_dq_v2", n_tr, idx_tuple)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        pos_map = [-1] * n_tr
        for pos, idx in enumerate(idx_tuple):
            pos_map[idx] = pos
        pos_c = "{" + ", ".join(str(p) for p in pos_map) + "}"
        hdr = _MLX_HEADER + f"constant int POS_MAP[{n_tr}] = {pos_c};\n"
        src = f"""
            const int N_TR = {n_tr};
            uint tid = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            if (tid >= uint(N_TR) * ncell) return;
            uint tr = tid / ncell;
            uint c = tid % ncell;
            int pos = POS_MAP[tr];
            float base = acc_in[tid];
            out[tid] = (pos >= 0) ? (base + dq_in[uint(pos) * ncell + c]) : base;
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = metal_kernel(
            name=f"mps_accum_dq_v2_n{n_tr}_k{len(idx_tuple)}_{ktag}",
            input_names=["meta_i", "acc_in", "dq_in"],
            output_names=["out"],
            header=hdr,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    total = n_tr * ncell
    gx = ((total + 255) // 256) * 256
    meta_i = mx.array([ncell], dtype=mx.int32)
    (out_mx,) = kern(
        inputs=[meta_i, acc_tr_mx, dq_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tr, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return out_mx


def accum_surface_dq_mlx(
    acc_tr_mx: Any,
    sfc_dq_mx: Any,
    idx_tuple: tuple[int, ...],
) -> Any:
    """Add 1-D bottom-layer ``sfc_dq_mx[pos, col]`` onto ``acc_tr_mx[idx, -1, col]``."""
    if not idx_tuple:
        return acc_tr_mx
    n_tr, nlev, ncols = acc_tr_mx.shape
    ncell = nlev * ncols
    key = ("accum_sfc_dq_v2", n_tr, nlev, idx_tuple)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        pos_map = [-1] * n_tr
        for pos, idx in enumerate(idx_tuple):
            pos_map[idx] = pos
        pos_c = "{" + ", ".join(str(p) for p in pos_map) + "}"
        hdr = _MLX_HEADER + f"constant int POS_MAP[{n_tr}] = {pos_c};\n"
        src = f"""
            const int N_TR = {n_tr};
            const int NLEV = {nlev};
            uint tid = thread_position_in_grid.x;
            uint ncols = uint(meta_i[0]);
            uint ncell = uint(NLEV) * ncols;
            if (tid >= uint(N_TR) * ncell) return;
            uint tr = tid / ncell;
            uint rem = tid % ncell;
            uint lev = rem / ncols;
            int pos = POS_MAP[tr];
            float base = acc_in[tid];
            if (pos >= 0 && int(lev) == (NLEV - 1)) {{
                uint col = rem % ncols;
                out[tid] = base + sfc_dq[uint(pos) * ncols + col];
            }} else {{
                out[tid] = base;
            }}
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = metal_kernel(
            name=f"mps_accum_sfc_dq_v2_n{n_tr}_l{nlev}_k{len(idx_tuple)}_{ktag}",
            input_names=["meta_i", "acc_in", "sfc_dq"],
            output_names=["out"],
            header=hdr,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    total = n_tr * ncell
    gx = ((total + 255) // 256) * 256
    meta_i = mx.array([ncols], dtype=mx.int32)
    (out_mx,) = kern(
        inputs=[meta_i, acc_tr_mx, sfc_dq_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tr, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return out_mx


def _gather_slices_mlx(src_mx: Any, idx_tuple: tuple[int, ...]) -> Any:
    _, nlev, ncols = src_mx.shape
    ncell = nlev * ncols
    k_len = len(idx_tuple)
    key = ("gather_slices_v2", idx_tuple)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        idx_c = "{" + ", ".join(str(i) for i in idx_tuple) + "}"
        hdr = _MLX_HEADER + f"constant int IDX_MAP[{k_len}] = {idx_c};\n"
        src = f"""
            const int K_LEN = {k_len};
            uint tid = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            if (tid >= uint(K_LEN) * ncell) return;
            uint k = tid / ncell;
            uint c = tid % ncell;
            out[tid] = src_in[uint(IDX_MAP[k]) * ncell + c];
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = metal_kernel(
            name=f"mps_gather_slices_v2_k{k_len}_{ktag}",
            input_names=["meta_i", "src_in"],
            output_names=["out"],
            header=hdr,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    total = k_len * ncell
    gx = ((total + 255) // 256) * 256
    meta_i = mx.array([ncell], dtype=mx.int32)
    (out_mx,) = kern(
        inputs=[meta_i, src_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_len, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return out_mx


def _sync_jax_slices_from_mlx(
    acc_tr_mx: Any,
    acc_tr_list: list[jax.Array],
    stale_in_jax: set[int],
    needed_indices: tuple[int, ...],
    mps_dev: Any,
) -> None:
    to_sync = tuple(i for i in needed_indices if i in stale_in_jax)
    if not to_sync:
        return
    sub_mx = _gather_slices_mlx(acc_tr_mx, to_sync)
    mx.eval(sub_mx)
    sub_j = jax.device_put(np.array(sub_mx, copy=False), mps_dev)
    for pos, idx in enumerate(to_sync):
        acc_tr_list[idx] = sub_j[pos]
        stale_in_jax.discard(idx)


@functools.lru_cache(maxsize=64)
def _get_stack_deltas_jit(k_len: int):
    @jax.jit
    def _stack(deltas: tuple[jax.Array, ...]):
        return jnp.stack(deltas, axis=0)

    return _stack


def _apply_jax_deltas_to_mlx(
    acc_tr_mx: Any,
    stale_in_jax: set[int],
    mod_indices: tuple[int, ...],
    deltas: tuple[jax.Array, ...],
) -> Any:
    if not mod_indices:
        return acc_tr_mx
    if len(deltas) == 1:
        d_mx = mx.array(np.array(deltas[0], copy=False))[None]
    else:
        stacked_j = _get_stack_deltas_jit(len(deltas))(deltas)
        d_mx = mx.array(np.array(stacked_j, copy=False))
    acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, d_mx, mod_indices)
    stale_in_jax.update(mod_indices)
    return acc_tr_mx


def _get_stage_plan(physics: Any, selection: Selection) -> list:
    """Split the terms into stages, in order.

    A stage is ``("metal", term)``, ``("fused_tracers", vdiff, convective)`` for
    the two tracer transports one kernel does together, or
    ``("jax_block", terms)``.
    """
    plans = _scoped(selection, "plan")
    if "stages" in plans:
        return plans["stages"]
    stages: list = []
    terms = list(physics.terms)
    i = 0
    while i < len(terms):
        mirror = selection.get(terms[i])
        following = selection.get(terms[i + 1]) if i + 1 < len(terms) else None
        if mirror is None:
            if (not stages or stages[-1][0] != "jax_block"
                    or selection.term_code is not None):
                stages.append(("jax_block", ()))
            stages[-1] = ("jax_block", (*stages[-1][1], terms[i]))
        elif (hasattr(following, "can_fuse")
              and following.can_fuse(terms[i], selection)):
            stages.append(("fused_tracers", terms[i], terms[i + 1]))
            i += 1
        else:
            stages.append(("metal", terms[i]))
        i += 1
    plans["stages"] = stages
    return stages


def _is_zero_atom(v: Any, zero_var_ids: set[int]) -> bool:
    if hasattr(v, "val"):
        return bool(np.all(np.asarray(v.val) == 0))
    return id(v) in zero_var_ids


def _compile_pruned_runner(
    raw_fn,
    sample_args: tuple[Any, ...],
    *,
    acc_tr_arg_pos: int | None = None,
    state_tr_arg_pos: int | None = None,
    n_tracers: int = 0,
):
    """Trace ``raw_fn`` once and compile a DCE-pruned ``@jax.jit`` runner."""
    closed, out_shapes = jax.make_jaxpr(raw_fn, return_shape=True)(*sample_args)
    jpr = closed.jaxpr
    consts = closed.consts

    zero_var_ids: set[int] = set()
    for eq in jpr.eqns:
        pname = eq.primitive.name
        if (
            pname
            in (
                "broadcast_in_dim",
                "reshape",
                "squeeze",
                "convert_element_type",
                "stop_gradient",
            )
            and len(eq.invars) == 1
            and len(eq.outvars) == 1
            and _is_zero_atom(eq.invars[0], zero_var_ids)
        ):
            zero_var_ids.add(id(eq.outvars[0]))
        elif (
            pname in ("add", "sub")
            and len(eq.invars) == 2
            and len(eq.outvars) == 1
            and _is_zero_atom(eq.invars[0], zero_var_ids)
            and _is_zero_atom(eq.invars[1], zero_var_ids)
        ):
            zero_var_ids.add(id(eq.outvars[0]))
        elif (
            pname == "mul"
            and len(eq.invars) == 2
            and len(eq.outvars) == 1
            and (
                _is_zero_atom(eq.invars[0], zero_var_ids)
                or _is_zero_atom(eq.invars[1], zero_var_ids)
            )
        ):
            zero_var_ids.add(id(eq.outvars[0]))

    elided_out_indices: set[int] = set()
    if acc_tr_arg_pos is not None and isinstance(out_shapes, tuple) and len(out_shapes) == 6:
        cur_u_s, cur_v_s, cur_t_s, cur_q_s, delta_tr_s, out_diag_s = out_shapes
        leaf_pos = len(
            jax.tree_util.tree_leaves((cur_u_s, cur_v_s, cur_t_s, cur_q_s))
        )
        new_delta_s = []
        for item in delta_tr_s:
            if item is None:
                new_delta_s.append(None)
            else:
                ov = jpr.outvars[leaf_pos]
                if _is_zero_atom(ov, zero_var_ids):
                    elided_out_indices.add(leaf_pos)
                    new_delta_s.append(None)
                else:
                    new_delta_s.append(item)
                leaf_pos += 1
        if elided_out_indices:
            out_shapes = (
                cur_u_s,
                cur_v_s,
                cur_t_s,
                cur_q_s,
                tuple(new_delta_s),
                out_diag_s,
            )

    _, out_tree = jax.tree_util.tree_flatten(out_shapes)
    active_outvars = [
        ov for idx, ov in enumerate(jpr.outvars) if idx not in elided_out_indices
    ]

    in_map = {id(v): idx for idx, v in enumerate(jpr.invars)}
    comp_out_list: list[int] = []
    pass_out_list: list[tuple[int, int]] = []
    for out_idx, ov in enumerate(active_outvars):
        src_idx = in_map.get(id(ov))
        if src_idx is not None:
            pass_out_list.append((out_idx, src_idx))
        else:
            comp_out_list.append(out_idx)

    comp_out = tuple(comp_out_list)
    pass_out = tuple(pass_out_list)
    n_out = len(active_outvars)

    live_ids = {
        id(active_outvars[j])
        for j in comp_out
        if not hasattr(active_outvars[j], "val")
    }
    kept_eqns_rev = []
    for eq in reversed(jpr.eqns):
        if any(id(ov) in live_ids for ov in eq.outvars):
            kept_eqns_rev.append(eq)
            for iv in eq.invars:
                if not hasattr(iv, "val"):
                    live_ids.add(id(iv))
    kept_eqns = list(reversed(kept_eqns_rev))

    kept_in = tuple(
        idx for idx, v in enumerate(jpr.invars) if id(v) in live_ids
    )
    const_ids = {id(c) for c in jpr.constvars}
    kept_const_indices = tuple(
        idx for idx, cv in enumerate(jpr.constvars) if id(cv) in live_ids
    )
    del const_ids

    read_acc_tr_indices: tuple[int, ...] = ()
    if acc_tr_arg_pos is not None and n_tracers > 0:
        acc_offset = sum(
            len(jax.tree_util.tree_leaves(a))
            for a in sample_args[:acc_tr_arg_pos]
        )
        read_acc_tr_indices = tuple(
            idx - acc_offset
            for idx in kept_in
            if acc_offset <= idx < acc_offset + n_tracers
        )

    read_state_tr_indices: tuple[int, ...] = ()
    if state_tr_arg_pos is not None and n_tracers > 0:
        st_offset = sum(
            len(jax.tree_util.tree_leaves(a))
            for a in sample_args[:state_tr_arg_pos]
        )
        read_state_tr_indices = tuple(
            idx - st_offset
            for idx in kept_in
            if st_offset <= idx < st_offset + n_tracers
        )

    if comp_out:
        slim_consts = [consts[i] for i in kept_const_indices]
        jpr_slim = jpr.replace(
            constvars=[jpr.constvars[i] for i in kept_const_indices],
            invars=[jpr.invars[i] for i in kept_in],
            outvars=[active_outvars[j] for j in comp_out],
            eqns=kept_eqns,
        )
        slim_jit = jax.jit(
            lambda *xs: jax.core.eval_jaxpr(jpr_slim, slim_consts, *xs)
        )
    else:
        slim_jit = None

    def _runner(*args):
        flat_in, _ = jax.tree_util.tree_flatten(args)
        flat_out = [None] * n_out
        if slim_jit is not None:
            res_comp = slim_jit(*(flat_in[i] for i in kept_in))
            for pos, out_idx in enumerate(comp_out):
                flat_out[out_idx] = res_comp[pos]
        for out_idx, src_idx in pass_out:
            flat_out[out_idx] = flat_in[src_idx]
        return jax.tree_util.tree_unflatten(out_tree, flat_out)

    if acc_tr_arg_pos is not None:
        return _runner, read_acc_tr_indices, read_state_tr_indices
    return _runner


def _get_entry_prep_jit(
    nlev: int,
    nlon: int,
    nlat: int,
    tracer_keys: tuple[str, ...],
    has_dycore_fields: bool,
):
    key = (nlev, nlon, nlat, tracer_keys, has_dycore_fields)
    fn = _ENTRY_CACHE.get(key)
    if fn is not None:
        return fn

    ncols = nlon * nlat

    @jax.jit
    def _entry(state: PhysicsState, dycore_fields: Any):
        u_col = state.u_wind.reshape(nlev, ncols)
        v_col = state.v_wind.reshape(nlev, ncols)
        t_col = state.temperature.reshape(nlev, ncols)
        q_col = state.specific_humidity.reshape(nlev, ncols)
        geo_col = state.geopotential.reshape(nlev, ncols)
        nsp_col = state.normalized_surface_pressure.reshape(ncols)
        state_tr_tup = tuple(
            state.tracers[nm].reshape(nlev, ncols) for nm in tracer_keys
        )
        state_tr_stack = (
            jnp.stack(state_tr_tup, axis=0)
            if tracer_keys
            else jnp.zeros((0, nlev, ncols), dtype=t_col.dtype)
        )
        tr_cols = {nm: state_tr_tup[i] for i, nm in enumerate(tracer_keys)}
        vec_state = PhysicsState(
            u_wind=u_col,
            v_wind=v_col,
            temperature=t_col,
            specific_humidity=q_col,
            geopotential=geo_col,
            normalized_surface_pressure=nsp_col,
            tracers=tr_cols,
        )
        vec_state_notr = PhysicsState(
            u_wind=u_col,
            v_wind=v_col,
            temperature=t_col,
            specific_humidity=q_col,
            geopotential=geo_col,
            normalized_surface_pressure=nsp_col,
            tracers={},
        )
        z = jnp.zeros((nlev, ncols), dtype=t_col.dtype)

        if has_dycore_fields:
            def _to_cols(x):
                if (
                    hasattr(x, "ndim")
                    and x.ndim >= 2
                    and x.shape[-2:] == (nlon, nlat)
                ):
                    return x.reshape(x.shape[:-2] + (ncols,))
                return x

            dycore_cols = jax.tree_util.tree_map(_to_cols, dycore_fields)
        else:
            dycore_cols = None
        return (
            vec_state,
            vec_state_notr,
            state_tr_tup,
            state_tr_stack,
            z,
            dycore_cols,
        )

    _ENTRY_CACHE[key] = _entry
    return _entry


def _get_entry_prep_notr_jit(
    nlev: int,
    nlon: int,
    nlat: int,
    has_dycore_fields: bool,
):
    key = ("notr", nlev, nlon, nlat, has_dycore_fields)
    fn = _ENTRY_CACHE.get(key)
    if fn is not None:
        return fn

    ncols = nlon * nlat

    @jax.jit
    def _entry_notr(state_notr: PhysicsState, dycore_fields: Any):
        u_col = state_notr.u_wind.reshape(nlev, ncols)
        v_col = state_notr.v_wind.reshape(nlev, ncols)
        t_col = state_notr.temperature.reshape(nlev, ncols)
        q_col = state_notr.specific_humidity.reshape(nlev, ncols)
        geo_col = state_notr.geopotential.reshape(nlev, ncols)
        nsp_col = state_notr.normalized_surface_pressure.reshape(ncols)
        vec_state_notr = PhysicsState(
            u_wind=u_col,
            v_wind=v_col,
            temperature=t_col,
            specific_humidity=q_col,
            geopotential=geo_col,
            normalized_surface_pressure=nsp_col,
            tracers={},
        )
        z = jnp.zeros((nlev, ncols), dtype=t_col.dtype)
        if has_dycore_fields:
            def _to_cols(x):
                if (
                    hasattr(x, "ndim")
                    and x.ndim >= 2
                    and x.shape[-2:] == (nlon, nlat)
                ):
                    return x.reshape(x.shape[:-2] + (ncols,))
                return x

            dycore_cols = jax.tree_util.tree_map(_to_cols, dycore_fields)
        else:
            dycore_cols = None
        return vec_state_notr, z, dycore_cols

    _ENTRY_CACHE[key] = _entry_notr
    return _entry_notr


def get_needed_state_tr_indices(
    physics: Any, tracer_keys: tuple[str, ...], selection: Selection | None = None
) -> tuple[int, ...] | None:
    """Return sorted ``tracer_keys`` indices read in JAX across ``physics``, or ``None`` if uncompiled."""
    needed: set[int] = {
        i
        for i, nm in enumerate(tracer_keys)
        if nm in _EXTRA_METAL_PREP_TRACERS
    }
    selection = selection or REGISTRY.select(physics)
    for stage in _get_stage_plan(physics, selection):
        if stage[0] != "jax_block":
            continue
        block_ids = tuple(id(t) for t in stage[1])
        sub_key = (block_ids, tracer_keys)
        st_reads = _scoped(selection, "block_reads").get(sub_key)
        if st_reads is None:
            return None
        needed.update(st_reads)
    return tuple(sorted(needed))


def _get_budget_spec(
    tracer_keys: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]:
    cached = _BUDGET_SPEC_CACHE.get(tracer_keys)
    if cached is not None:
        return cached
    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        _species_of,
    )

    tr_map = {nm: i for i, nm in enumerate(tracer_keys)}
    by_sp: dict[str, list[int]] = {}
    for nm in tracer_keys:
        if not nm.startswith("m_"):
            continue
        sp = _species_of(nm)
        if sp in DEPOSITED_SPECIES:
            by_sp.setdefault(sp, []).append(tr_map[nm])
    sp_names = tuple(sorted(by_sp.keys()))
    sp_groups = tuple(tuple(by_sp[sp]) for sp in sp_names)
    res = (sp_names, sp_groups)
    _BUDGET_SPEC_CACHE[tracer_keys] = res
    return res


def _run_aerosol_budget_mlx(
    diag: dict[str, Any],
    state_tr_mx: Any,
    acc_tr_mx: Any,
    tracer_keys: tuple[str, ...],
    dt_seconds: float,
    mps_dev: Any,
    mlx_ctx: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any | None]:
    """Compute ``gauge_aerosol_budget`` column integrals in MLX without 33-tracer JAX copies."""
    rho = diag.get("air_density")
    dz = diag.get("layer_thickness")
    if rho is None or dz is None or not tracer_keys:
        return diag, None
    sp_names, sp_groups = _get_budget_spec(tracer_keys)
    if not sp_names:
        return diag, None

    _, nlev, ncols = state_tr_mx.shape
    n_sp = len(sp_names)
    key = ("budget_col_v1", nlev, sp_groups)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        lines = []
        for s_idx, grp in enumerate(sp_groups):
            lines.append(f"float m_{s_idx} = 0.0f; float p_{s_idx} = 0.0f;")
        loop_lines = [
            "for (int lev = 0; lev < NLEV; ++lev) {",
            "    uint cell = uint(lev) * ncols + col;",
            "    float dm = rho[cell] * dz[cell];",
        ]
        for s_idx, grp in enumerate(sp_groups):
            m_terms = " + ".join(f"state_tr[{gi}u * ncell + cell]" for gi in grp)
            p_terms = " + ".join(f"acc_tr[{gi}u * ncell + cell]" for gi in grp)
            loop_lines.append(f"    m_{s_idx} += ({m_terms}) * dm;")
            loop_lines.append(f"    p_{s_idx} += ({p_terms}) * dm;")
        loop_lines.append("}")
        store_lines = []
        for s_idx in range(n_sp):
            store_lines.append(f"mp_out[{2 * s_idx}u * ncols + col] = m_{s_idx};")
            store_lines.append(f"mp_out[{2 * s_idx + 1}u * ncols + col] = p_{s_idx};")
        src = (
            f"const int NLEV = {nlev};\n"
            "uint col = thread_position_in_grid.x;\n"
            "uint ncols = uint(meta_i[0]);\n"
            "if (col >= ncols) return;\n"
            "uint ncell = uint(NLEV) * ncols;\n"
            + "\n".join(lines)
            + "\n"
            + "\n".join(loop_lines)
            + "\n"
            + "\n".join(store_lines)
        )
        kern = metal_kernel(
            name=f"mps_budget_col_l{nlev}_s{n_sp}",
            input_names=["meta_i", "rho", "dz", "state_tr", "acc_tr"],
            output_names=["mp_out"],
            header=_MLX_HEADER,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    rho_mx = (
        get_col_diag_mlx(mlx_ctx, diag, "air_density")
        if mlx_ctx is not None
        else mx.array(np.array(rho, copy=False))
    )
    dz_mx = (
        get_col_diag_mlx(mlx_ctx, diag, "layer_thickness")
        if mlx_ctx is not None
        else mx.array(np.array(dz, copy=False))
    )
    meta_i = mx.array([ncols], dtype=mx.int32)
    gx = ((ncols + 255) // 256) * 256
    (mp_mx,) = kern(
        inputs=[meta_i, rho_mx, dz_mx, state_tr_mx, acc_tr_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(2 * n_sp, ncols)],
        output_dtypes=[mx.float32],
    )
    return (sp_names, mp_mx), mps_dev


def _finish_aerosol_budget_jax(
    diag: dict[str, Any],
    sp_names: tuple[str, ...],
    mp_j: jax.Array,
    dt_seconds: float,
) -> dict[str, Any]:
    prev_expected = diag.get(_BUDGET_CARRY_KEY)
    has_prev = isinstance(prev_expected, dict) and all(
        sp in prev_expected for sp in sp_names
    )
    f_key = (sp_names, has_prev)
    fin_fn = _BUDGET_FINISH_CACHE.get(f_key)
    if fin_fn is None:
        @jax.jit
        def fin_fn(mp_arr, prev_exp, dt_f):
            valid = (
                prev_exp.get("_valid", jnp.float32(0.0)) * jnp.float32(1.0)
                if has_prev
                else jnp.float32(0.0)
            )
            inv_dt = 1.0 / dt_f
            updates = {}
            expected = {}
            for idx, sp in enumerate(sp_names):
                mass = mp_arr[2 * idx]
                ptend = mp_arr[2 * idx + 1]
                updates[f"budget_mass_{sp}"] = mass
                updates[f"budget_ptend_{sp}"] = ptend
                if has_prev:
                    updates[f"budget_dyn_{sp}"] = (
                        valid * (mass - prev_exp[sp]) * inv_dt
                    )
                else:
                    updates[f"budget_dyn_{sp}"] = jnp.zeros_like(mass)
                expected[sp] = mass + dt_f * ptend
            expected["_valid"] = jnp.ones((), dtype=mp_arr.dtype)
            return updates, expected

        _BUDGET_FINISH_CACHE[f_key] = fin_fn

    updates, expected = fin_fn(
        mp_j, prev_expected if has_prev else None, jnp.float32(dt_seconds)
    )
    return {**diag, **updates, _BUDGET_CARRY_KEY: expected}


@functools.lru_cache(maxsize=16)
def _get_exit_reshape_partial_jit(
    nlev: int, nlon: int, nlat: int, k_nonneg: int
):
    @jax.jit
    def _reshape(acc_u, acc_v, acc_t, acc_q, nonneg_stack):
        u3 = acc_u.reshape(nlev, nlon, nlat)
        v3 = acc_v.reshape(nlev, nlon, nlat)
        t3 = acc_t.reshape(nlev, nlon, nlat)
        q3 = acc_q.reshape(nlev, nlon, nlat)
        nn_tup = tuple(
            nonneg_stack[i].reshape(nlev, nlon, nlat) for i in range(k_nonneg)
        )
        return u3, v3, t3, q3, nn_tup

    return _reshape


def _finalize_inside_jit(
    vec_state: PhysicsState,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tracers: dict[str, jax.Array],
    diag: dict,
    dt_seconds: float,
    nlev: int,
    nlon: int,
    nlat: int,
    slot_names: tuple[str, ...],
    step_local_keys: frozenset[str],
    internal_keys: frozenset[str],
):
    diag = {
        **diag,
        "_prev_step": {
            "specific_humidity": vec_state.specific_humidity,
            "q_tendency": acc_q,
        },
    }
    diag = gauge_aerosol_budget(diag, vec_state, acc_tracers, dt_seconds)
    tendencies = PhysicsTendency(
        u_wind=acc_u.reshape(nlev, nlon, nlat),
        v_wind=acc_v.reshape(nlev, nlon, nlat),
        temperature=acc_t.reshape(nlev, nlon, nlat),
        specific_humidity=acc_q.reshape(nlev, nlon, nlat),
        tracers={
            nm: fld.reshape(nlev, nlon, nlat)
            for nm, fld in acc_tracers.items()
        },
    )
    if slot_names and POST_PHYSICS_STATE_KEY not in diag:
        like = vec_state.temperature
        fields = {nm: jnp.zeros_like(like) for nm in slot_names}
        slot_tr = {
            nm: val
            for nm, val in fields.items()
            if nm not in ("temperature", "specific_humidity")
        }
        diag[POST_PHYSICS_STATE_KEY] = {
            "temperature": fields["temperature"],
            "specific_humidity": fields["specific_humidity"],
            "tracers": slot_tr,
            "valid": jnp.zeros((), dtype=like.dtype),
        }

    drop_keys = step_local_keys | internal_keys
    clean_diag = {k: v for k, v in diag.items() if k not in drop_keys}
    working = vec_state.temperature.dtype

    def _pin(x):
        if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating):
            return x.astype(working)
        return x

    return jax.tree.map(_pin, tendencies), jax.tree.map(_pin, clean_diag)


def _get_or_compile_jax_block(
    selection: Selection,
    terms: tuple[Any, ...],
    tracer_keys: tuple[str, ...],
    dt_seconds: float,
    band_config: Any,
    in_treedef: Any,
    sample_args: tuple[Any, ...] | None,
) -> tuple[Any, tuple[int, ...], tuple[int, ...]] | None:
    """Compile ``terms``, which run as jcm's own code, into one function.

    Returns the function, the tracers whose running tendency it reads and those
    whose value it reads; ``None`` if it is not compiled yet and there are no
    ``sample_args`` to compile it for. Like jcm's own loop it closes over the
    terms, so their parameters are concrete while it is traced.
    """
    block_ids = tuple(id(t) for t in terms)
    key = (
        block_ids,
        tracer_keys,
        dt_seconds,
        band_config,
        in_treedef,
    )
    blocks = _scoped(selection, "block")
    cached = blocks.get(key)
    if cached is not None or sample_args is None:
        return cached

    def _raw_block(
        vec_state_notr: PhysicsState,
        state_tr_tup: tuple[jax.Array, ...],
        acc_u: jax.Array,
        acc_v: jax.Array,
        acc_t: jax.Array,
        acc_q: jax.Array,
        acc_tr_tup: tuple[jax.Array, ...],
        dyn_diag: dict,
        forcing: ForcingData,
        terrain: TerrainData,
    ):
        state_tracers = {
            nm: state_tr_tup[i] for i, nm in enumerate(tracer_keys)
        }
        vstate = vec_state_notr.copy(tracers=state_tracers)
        delta_tr: dict[str, jax.Array | None] = {nm: None for nm in tracer_keys}
        cur_u, cur_v, cur_t, cur_q = acc_u, acc_v, acc_t, acc_q
        diag = {
            **dyn_diag,
            "_dt_seconds": dt_seconds,
            "_band_config": band_config,
        }
        for term in terms:
            run_tracers = {
                nm: (
                    acc_tr_tup[i]
                    if delta_tr[nm] is None
                    else acc_tr_tup[i] + delta_tr[nm]
                )
                for i, nm in enumerate(tracer_keys)
            }
            diag["_tendency_run"] = {
                "u_wind": cur_u,
                "v_wind": cur_v,
                "temperature": cur_t,
                "specific_humidity": cur_q,
                "tracers": run_tracers,
            }
            tend, diag = term(vstate, diag, forcing, terrain)
            for nm, td in tend.tracers.items():
                if nm in delta_tr:
                    prev_d = delta_tr[nm]
                    delta_tr[nm] = td if prev_d is None else (prev_d + td)
            cur_u = cur_u + tend.u_wind
            cur_v = cur_v + tend.v_wind
            cur_t = cur_t + tend.temperature
            cur_q = cur_q + tend.specific_humidity

        delta_tr_tup = tuple(delta_tr[nm] for nm in tracer_keys)
        out_diag = {
            k: v
            for k, v in diag.items()
            if k not in ("_dt_seconds", "_band_config", "_tendency_run")
        }
        return (
            cur_u,
            cur_v,
            cur_t,
            cur_q,
            delta_tr_tup,
            out_diag,
        )

    compiled = _compile_pruned_runner(
        _raw_block,
        sample_args,
        acc_tr_arg_pos=6,
        state_tr_arg_pos=1,
        n_tracers=len(tracer_keys),
    )
    blocks[key] = compiled
    # Another version of the block, compiled for other diagnostics, may read
    # other tracers.
    reads = _scoped(selection, "block_reads")
    reads[(block_ids, tracer_keys)] = frozenset(compiled[2]).union(
        reads.get((block_ids, tracer_keys), ()))
    return compiled


def _run_exit_only_pruned(
    tracer_keys: tuple[str, ...],
    dt_seconds: float,
    nlev: int,
    nlon: int,
    nlat: int,
    slot_names: tuple[str, ...],
    step_local_keys: frozenset[str],
    internal_keys: frozenset[str],
    call_args: tuple[Any, ...],
):
    in_treedef = jax.tree_util.tree_structure(call_args)
    key = (
        tracer_keys,
        dt_seconds,
        nlev,
        nlon,
        nlat,
        slot_names,
        step_local_keys,
        internal_keys,
        in_treedef,
    )
    runner = _EXIT_CACHE.get(key)
    if runner is None:
        def _raw_exit(
            vec_state_notr: PhysicsState,
            state_tr_tup: tuple[jax.Array, ...],
            acc_u: jax.Array,
            acc_v: jax.Array,
            acc_t: jax.Array,
            acc_q: jax.Array,
            acc_tr_stack: jax.Array,
            dyn_diag: dict,
        ):
            vstate = vec_state_notr.copy(
                tracers={nm: state_tr_tup[i] for i, nm in enumerate(tracer_keys)}
            )
            acc_tracers = {nm: acc_tr_stack[i] for i, nm in enumerate(tracer_keys)}
            return _finalize_inside_jit(
                vstate,
                acc_u,
                acc_v,
                acc_t,
                acc_q,
                acc_tracers,
                dyn_diag,
                dt_seconds,
                nlev,
                nlon,
                nlat,
                slot_names,
                step_local_keys,
                internal_keys,
            )

        runner = _compile_pruned_runner(_raw_exit, call_args)
        _EXIT_CACHE[key] = runner

    return runner(*call_args)


def _step_settings(physics: Any, selection: Selection) -> dict[str, Any]:
    """Work out what each kernel must hand back to JAX in this composition.

    The ``*_jax_readers`` are the names of the terms that read a kernel's
    result as a JAX array. A kernel with no such reader keeps the result on the
    GPU and puts NaNs of the right shape in the diagnostics. That is only done
    with every mirror in use: a model in which some have stepped aside runs
    slower, and needs no analysis of who reads what.
    """
    names = {id(t): getattr(t, "name", "") for t in physics.terms}

    def declares(term, *keys):
        declared = (set(getattr(term, "requires", ()))
                    | set(getattr(term, "optional_requires", ())))
        return bool(declared.intersection(keys))

    def readers(*keys, after=()):
        # A term that could run as a kernel and does not reads whatever it
        # likes, and so may the terms that usually take its results from the
        # GPU, or one that nobody has looked at: everything is handed back then.
        found = sorted({**selection.skipped, **selection.unfamiliar})
        for term in after or physics.terms:
            mirror = selection.get(term)
            if mirror is not None:
                if mirror.reads_in_jax().intersection(keys):
                    found.append(names[id(term)])
            elif declares(term, *keys):
                if class_path(term) not in _SURFACE_READERS.get(keys[0], ()):
                    found.append(names[id(term)])
        return tuple(found)

    terms = list(physics.terms)
    convection = next((i for i, t in enumerate(terms)
                       if selection.name_of(t) == "TiedtkeConvection"), None)
    after_convection = [] if convection is None else terms[convection + 1:]
    gravity_waves = [i for i, t in enumerate(terms[:-1])
                     if selection.name_of(t) == "HinesGwd"
                     and getattr(selection.get(terms[i + 1]),
                                 "takes_pending_gravity_waves", False)]
    return {
        "band_config": physics.band_config,
        "jam_jax_readers": readers("_jam_state"),
        "act_jax_readers": readers("_jam_activation"),
        "act_cell_jax_readers": readers(*_ACTIVATION_CELLS),
        "vdiff_3d_jax_readers": readers("vertical_diffusion"),
        "conv_jax_readers": (readers("convection", after=after_convection)
                             if after_convection else ()),
        # Convection need not publish the state it leaves if no one reads it.
        "skip_post_conv_thermo": selection.complete and not any(
            declares(t, "thermo_run") for t in after_convection),
        "fuse_hines_into_sso": bool(gravity_waves),
    }


def compute_tendencies(
    physics: Any,
    state: PhysicsState,
    forcing: ForcingData,
    terrain: TerrainData,
    prev_physics_data: Any = None,
    *,
    selection: Selection | None = None,
    mlx_bridge: dict[str, Any] | None = None,
):
    """Compute the physics tendencies of one step.

    The mirror of ``ComposablePhysics.compute_tendencies``, whose arguments and
    results these are. With ``mlx_bridge``, the MLX-resident run loop's
    fields, the tracers are taken from it and the tracer tendencies left on the
    GPU: the return value is then ``(tendencies, acc_tr_mx, diagnostics)``.

    ``selection`` overrides which mirrors are used (the parity check uses it to
    isolate one).
    """
    selection = selection or REGISTRY.select(physics)
    nlev, nlon, nlat = state.temperature.shape
    ncols = nlon * nlat
    mps_dev = runtime.device()

    dyn_diag: dict[str, Any] = {}
    if prev_physics_data is not None:
        for k, v in prev_physics_data.items():
            if k not in ("_dt_seconds", "_band_config", "_tendency_run"):
                dyn_diag[k] = v

    has_dycore = "_dycore_fields" in dyn_diag
    dycore_raw = dyn_diag.pop("_dycore_fields", None)

    if mlx_bridge is not None:
        tracer_keys = mlx_bridge["tracer_keys"]
        n_tr = len(tracer_keys)
        tr_idx_map = mlx_bridge["tr_idx_map"]
        state_tr_mx = mlx_bridge["state_tr_mx"]
        state_tr_tup = mlx_bridge["state_tr_tup"]
        vec_state_notr, z, dycore_cols = _get_entry_prep_notr_jit(
            nlev, nlon, nlat, has_dycore
        )(state, dycore_raw)
        vec_state = vec_state_notr.copy(
            tracers={nm: state_tr_tup[i] for i, nm in enumerate(tracer_keys)}
        )
        acc_tr_mx = (
            mx.zeros((n_tr, nlev, ncols), dtype=mx.float32)
            if n_tr > 0
            else mx.zeros((0, nlev, ncols), dtype=mx.float32)
        )
    else:
        tracer_keys = tuple(state.tracers.keys())
        n_tr = len(tracer_keys)
        tr_idx_map = {nm: i for i, nm in enumerate(tracer_keys)}
        (
            vec_state,
            vec_state_notr,
            state_tr_tup,
            state_tr_stack,
            z,
            dycore_cols,
        ) = _get_entry_prep_jit(nlev, nlon, nlat, tracer_keys, has_dycore)(
            state, dycore_raw
        )
        if n_tr > 0:
            state_tr_mx = mx.array(np.array(state_tr_stack, copy=False))
            acc_tr_mx = mx.zeros((n_tr, nlev, ncols), dtype=mx.float32)
        else:
            state_tr_mx = mx.zeros((0, nlev, ncols), dtype=mx.float32)
            acc_tr_mx = mx.zeros((0, nlev, ncols), dtype=mx.float32)
        del state_tr_stack

    acc_u = z
    acc_v = z
    acc_t = z
    acc_q = z
    acc_tr_list = [z] * n_tr

    stale_in_jax: set[int] = set()
    settings_cache = _scoped(selection, "settings")
    if physics.band_config not in settings_cache:
        settings_cache[physics.band_config] = (
            _step_settings(physics, selection),
            physics._slot_names() if physics.post_physics_fields() else (),
        )
    settings, slot_names = settings_cache[physics.band_config]
    step_local_keys = physics._STEP_LOCAL_KEYS
    internal_keys = physics._INTERNAL_DIAGNOSTIC_KEYS
    stages = _get_stage_plan(physics, selection)
    mlx_ctx: dict[str, Any] = {
        **settings,
        "mirrors": selection,
        "acc_tr_is_zero": True,
    }
    if mlx_bridge is not None:
        for bk in (
            "mlx_out3d_accum",
            "mlx_out3d_placeholders",
            "prev_conv_raw_mx",
            "prev_kh_mx",
            "prev_tke_thv_mx",
            "prev_x0_sync_mx",
            "prev_post_temp_mx",
            "prev_post_valid",
            "x0_pos_map",
            "rad_step_int",
            "solar_host",
            "materialize_final_carry",
        ):
            if bk in mlx_bridge and mlx_bridge[bk] is not None:
                mlx_ctx[bk] = mlx_bridge[bk]
        if "prev_tke_thv_mx" in mlx_ctx:
            mlx_ctx["tke_mx"] = mlx_ctx["prev_tke_thv_mx"][0]

    if "rad_step_int" not in mlx_ctx and "radiation" in dyn_diag:
        # The run loop counts steps on the host; a step by itself reads it here.
        mlx_ctx["rad_step_int"] = int(
            np.asarray(dyn_diag["radiation"].step).reshape(-1)[0])

    if has_dycore:
        dyn_diag["_dycore_fields"] = dycore_cols

    dt_seconds = float(physics.dt_seconds)
    band_config = physics.band_config

    def flush(stage=None, reads=None):
        """Apply results left pending on the GPU that ``stage`` does not take.

        ``reads`` is the set of tracers a JAX stage reads the tendency of, if
        known: a pending tendency it does not read can stay pending.
        """
        nonlocal acc_u, acc_v, acc_t, acc_tr_mx, dyn_diag
        mirror = selection.get(stage[1]) if stage and stage[0] == "metal" else None
        if (mlx_ctx.get("pending_gwd_d3_mx") is not None
                and not getattr(mirror, "takes_pending_gravity_waves", False)):
            from jcm_metal.kernels import hines

            acc_u, acc_v, acc_t = hines.flush_pending(
                acc_u, acc_v, acc_t, mlx_ctx, mps_dev)
        if (mlx_ctx.get("emi_pending", False)
                and not getattr(mirror, "defers_emissions", False)):
            from jcm_metal.kernels import emissions

            acc_tr_mx, dyn_diag = emissions.flush_pending(
                acc_tr_mx, stale_in_jax, mlx_ctx, dyn_diag, mps_dev)
        if (mlx_ctx.get("pending_qc_qi_dq_mx") is not None
                and not getattr(mirror, "takes_pending_cloud_water", False)
                and (reads is None
                     or not reads.isdisjoint(mlx_ctx["pending_qc_qi_idx"]))):
            indices = mlx_ctx.pop("pending_qc_qi_idx")
            acc_tr_mx = accum_tracer_dq_mlx(
                acc_tr_mx, mlx_ctx.pop("pending_qc_qi_dq_mx"), indices)
            stale_in_jax.update(indices)
            mlx_ctx["acc_tr_is_zero"] = False

    def run_mirror(call, **extra):
        nonlocal acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
        before = acc_tr_mx
        acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag = call(
            vec_state=vec_state, state_tr_mx=state_tr_mx,
            acc_u=acc_u, acc_v=acc_v, acc_t=acc_t, acc_q=acc_q,
            acc_tr_mx=acc_tr_mx, stale_in_jax=stale_in_jax, mlx_ctx=mlx_ctx,
            tr_idx_map=tr_idx_map, dyn_diag=dyn_diag, dt_seconds=dt_seconds,
            forcing=forcing, terrain=terrain, mps_dev=mps_dev, **extra)
        if acc_tr_mx is not before:
            mlx_ctx["acc_tr_is_zero"] = False

    for stage in stages:
        if stage[0] == "metal":
            flush(stage)
            run_mirror(selection.get(stage[1]))
            continue
        if stage[0] == "fused_tracers":
            flush(stage)
            run_mirror(selection.get(stage[2]).run_fused, vdiff_term=stage[1])
            continue

        _, terms = stage

        def block_args():
            return (vec_state_notr, state_tr_tup, acc_u, acc_v,
                    acc_t, acc_q, tuple(acc_tr_list), dyn_diag, forcing, terrain)

        def lookup(sample_args=None):
            return _get_or_compile_jax_block(
                selection=selection, terms=terms, tracer_keys=tracer_keys,
                dt_seconds=dt_seconds, band_config=band_config,
                in_treedef=jax.tree_util.tree_structure(block_args()),
                sample_args=sample_args)

        compiled = lookup()
        flush(stage, None if compiled is None else frozenset(compiled[1]))
        # Applying a pending result can add a diagnostic, and with it change
        # which compiled version fits.
        compiled = lookup()
        # A block not compiled yet may read anything.
        reads = (compiled[1] if compiled is not None
                 else tuple(sorted(stale_in_jax)))
        if reads and stale_in_jax:
            _sync_jax_slices_from_mlx(
                acc_tr_mx, acc_tr_list, stale_in_jax, reads, mps_dev)
        if compiled is None:
            compiled = lookup(sample_args=block_args())
        acc_u, acc_v, acc_t, acc_q, delta_tr_tup, dyn_diag = compiled[0](
            *block_args())
        changed = [(i, d) for i, d in enumerate(delta_tr_tup) if d is not None]
        if changed:
            acc_tr_mx = _apply_jax_deltas_to_mlx(
                acc_tr_mx, stale_in_jax, tuple(i for i, _ in changed),
                tuple(d for _, d in changed))
            mlx_ctx["acc_tr_is_zero"] = False
    flush()

    if mlx_bridge is not None:
        if "next_conv_raw_mx" in mlx_ctx:
            mlx_bridge["next_conv_raw_mx"] = mlx_ctx["next_conv_raw_mx"]
        if "next_kh_mx" in mlx_ctx:
            mlx_bridge["next_kh_mx"] = mlx_ctx["next_kh_mx"]
        if "next_tke_thv_mx" in mlx_ctx:
            mlx_bridge["next_tke_thv_mx"] = mlx_ctx["next_tke_thv_mx"]
        nonneg_tr_indices: tuple[int, ...] = mlx_bridge["nonneg_tr_indices"]
        budget_info, _ = _run_aerosol_budget_mlx(
            dyn_diag,
            state_tr_mx,
            acc_tr_mx,
            tracer_keys,
            dt_seconds,
            mps_dev,
            mlx_ctx=mlx_ctx,
        )
        nonneg_mx = (
            _gather_slices_mlx(acc_tr_mx, nonneg_tr_indices)
            if nonneg_tr_indices
            else None
        )
        eval_items = [acc_tr_mx]
        if "next_conv_raw_mx" in mlx_ctx:
            eval_items.append(mlx_ctx["next_conv_raw_mx"])
        if "next_kh_mx" in mlx_ctx:
            eval_items.append(mlx_ctx["next_kh_mx"])
        if "next_tke_thv_mx" in mlx_ctx:
            eval_items.append(mlx_ctx["next_tke_thv_mx"])
        mlx_out3d_end = mlx_ctx.get("mlx_out3d_accum")
        if mlx_out3d_end:
            eval_items.extend(mlx_out3d_end.values())
        if isinstance(budget_info, tuple):
            eval_items.append(budget_info[1])
        if nonneg_mx is not None:
            eval_items.append(nonneg_mx)
        mx.eval(*eval_items)

        if isinstance(budget_info, tuple):
            sp_names, mp_mx = budget_info
            mp_j = jax.device_put(np.array(mp_mx, copy=False), mps_dev)
            dyn_diag = _finish_aerosol_budget_jax(
                dyn_diag, sp_names, mp_j, dt_seconds
            )
        nonneg_j = (
            jax.device_put(np.array(nonneg_mx, copy=False), mps_dev)
            if nonneg_mx is not None
            else jnp.zeros((0, nlev, ncols), dtype=z.dtype)
        )
        u3, v3, t3, q3, nn_tup = _get_exit_reshape_partial_jit(
            nlev, nlon, nlat, len(nonneg_tr_indices)
        )(acc_u, acc_v, acc_t, acc_q, nonneg_j)
        nonneg_tends = {
            tracer_keys[idx]: nn_tup[pos]
            for pos, idx in enumerate(nonneg_tr_indices)
        }
        tend_partial = PhysicsTendency(
            u_wind=u3,
            v_wind=v3,
            temperature=t3,
            specific_humidity=q3,
            tracers=nonneg_tends,
        )
        dyn_diag = {
            **dyn_diag,
            "_prev_step": {
                "specific_humidity": vec_state_notr.specific_humidity,
                "q_tendency": acc_q,
            },
        }
        if slot_names and POST_PHYSICS_STATE_KEY not in dyn_diag:
            slot_tr = {
                nm: z
                for nm in slot_names
                if nm not in ("temperature", "specific_humidity")
            }
            dyn_diag[POST_PHYSICS_STATE_KEY] = {
                "temperature": z,
                "specific_humidity": z,
                "tracers": slot_tr,
                "valid": jnp.zeros((), dtype=z.dtype),
            }
        drop_keys = step_local_keys | internal_keys
        clean_diag = {k: v for k, v in dyn_diag.items() if k not in drop_keys}
        return tend_partial, acc_tr_mx, clean_diag

    if n_tr > 0:
        mx.eval(acc_tr_mx)
        acc_tr_stack_j = jax.device_put(np.array(acc_tr_mx, copy=False), mps_dev)
    else:
        acc_tr_stack_j = jnp.zeros((0, nlev, ncols), dtype=z.dtype)

    exit_args = (
        vec_state_notr,
        state_tr_tup,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_stack_j,
        dyn_diag,
    )
    return _run_exit_only_pruned(
        tracer_keys=tracer_keys,
        dt_seconds=dt_seconds,
        nlev=nlev,
        nlon=nlon,
        nlat=nlat,
        slot_names=slot_names,
        step_local_keys=step_local_keys,
        internal_keys=internal_keys,
        call_args=exit_args,
    )
