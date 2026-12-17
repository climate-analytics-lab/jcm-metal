"""The semi-Lagrangian dycore step on Apple Metal, for the run loop.

:func:`step_bundle` returns the functions that advance a jcm
:class:`~jcm.dycore.dinosaur.dycore.DinosaurDycore` by one step with the nodal
tracers resident in MLX memory (:mod:`jcm_metal.dycore.sl_metal`). The step is
dinosaur's Crank-Nicolson RK2 semi-Lagrangian step, split into the JAX stages
below and the Metal kernels between them. What differs from dinosaur is how the
work is arranged, not what is computed:

1. The departure-point solves use a static binary search
   (:func:`_searchsorted_right_static`) in place of ``jnp.searchsorted``, which
   lowers to a host-synchronised ``while`` loop on ``mps``, and the 2-D
   surface-pressure departure points are solved on their own
   (:func:`_departure_2d_fast`).
2. The horizontal Lagrange stencil is computed once per stage and shared by
   the winds, temperature and every nodal tracer, which the Metal kernels
   interpolate in one pass.
3. In stage 1 only the tracers that ``nodal_velocities`` or
   ``nonadvective_terms`` read (humidity and the cloud condensates) are
   transported: the other tracers are recomputed from ``x0`` in stage 2.
4. With a hybrid-coordinate primitive-equation core the nonadvective terms and
   velocities are formed from one batched spectral transform
   (``_fast_nonadv_and_vel``).

The functions depend on the dycore only through the attributes read in
:func:`_build`; :func:`step_bundle` rebuilds them when any of those changes.
"""

from __future__ import annotations

from functools import partial
import weakref

import jax
import jax.numpy as jnp
import numpy as np
from dinosaur import primitive_equations, semi_lagrangian, spherical_harmonic

from jcm_metal.dycore import sl_metal as _sl_metal


def _searchsorted_right_static(
    sorted_1d_np: np.ndarray, x: jnp.ndarray
) -> jnp.ndarray:
    """Branchless `jnp.searchsorted(sorted_1d_np, x, side='right')`."""
    n = int(sorted_1d_np.shape[0])
    tbl = jnp.asarray(sorted_1d_np, dtype=x.dtype)
    idx = jnp.zeros(x.shape, dtype=jnp.int32)
    step = 1 << (n.bit_length() - 1)
    while step > 0:
        cand = idx + step
        in_b = cand <= n
        val = tbl[jnp.minimum(cand - 1, n - 1)]
        idx = jnp.where(in_b & (val <= x), cand, idx)
        step >>= 1
    return idx


def _horizontal_stencil_fast(
    grid: spherical_harmonic.Grid,
    lon: jnp.ndarray,
    sin_lat: jnp.ndarray,
    order: str,
    *,
    want_linear_subweights: bool = False,
):
    """Compute horizontal Lagrange stencil without `jnp.searchsorted`."""
    offsets = semi_lagrangian._stencil_offsets(order)
    lon = jnp.asarray(lon)
    sin_lat = jnp.clip(jnp.asarray(sin_lat), -1.0, 1.0)
    cos_lat = jnp.sqrt(jnp.maximum(1.0 - jnp.square(sin_lat), 1e-12))
    phi = jnp.arctan2(sin_lat, cos_lat)

    longitudes = grid.nodal_axes[0]
    lon_spacing = 2.0 * np.pi / grid.longitude_nodes
    lon_cell = jnp.floor((lon - longitudes[0]) / lon_spacing).astype(jnp.int32)
    lon_stencil = lon_cell[..., jnp.newaxis] + offsets
    lon_nodes = lon_stencil * lon_spacing + longitudes[0]
    lon_weights = semi_lagrangian._lagrange_weights(lon, lon_nodes)
    lon_index = lon_stencil % grid.longitude_nodes

    phi_extended = semi_lagrangian._latitude_halo_axis(grid)
    lat_cell = _searchsorted_right_static(phi_extended, phi) - 1
    lat_cell = jnp.clip(
        lat_cell, -offsets[0], phi_extended.size - 1 - offsets[-1]
    )
    lat_stencil = lat_cell[..., jnp.newaxis] + offsets
    lat_nodes = jnp.asarray(phi_extended, dtype=phi.dtype)[lat_stencil]
    lat_weights = semi_lagrangian._lagrange_weights(phi, lat_nodes)

    stencil = semi_lagrangian._HorizontalStencil(
        lon_index=lon_index,
        lat_index=lat_stencil,
        lon_weights=lon_weights,
        lat_weights=lat_weights,
        extended_latitude_size=phi_extended.size,
    )
    if not want_linear_subweights:
        return stencil, None, None
    cell = semi_lagrangian._linear_cell_slice(order)
    lin_lon_w = semi_lagrangian._lagrange_weights(lon, lon_nodes[..., cell])
    lin_lat_w = semi_lagrangian._lagrange_weights(phi, lat_nodes[..., cell])
    return stencil, lin_lon_w, lin_lat_w






def _bilinear_pack_2d(
    fields_b: jnp.ndarray,
    grid: spherical_harmonic.Grid,
    h_stencil: semi_lagrangian._HorizontalStencil,
) -> jnp.ndarray:
    """Evaluate 2-D bilinear interpolation across `(B, [levels,] nlon, nlat)`."""
    ext = semi_lagrangian._extend_with_pole_halo(fields_b, grid)
    nlat_ext = ext.shape[-1]
    nlon = grid.longitude_nodes
    b_dim = fields_b.shape[0]
    has_lev = fields_b.ndim == 4
    if has_lev:
        nlev = fields_b.shape[1]
        flat_src = jnp.moveaxis(ext, 0, -1).reshape(-1, b_dim)
        lev_base = (
            jnp.arange(nlev, dtype=jnp.int32)[:, None, None] * (nlon * nlat_ext)
        )
    else:
        flat_src = jnp.moveaxis(ext, 0, -1).reshape(-1, b_dim)
        lev_base = 0

    acc = jnp.zeros(
        h_stencil.lon_index.shape[:-1] + (b_dim,), dtype=fields_b.dtype
    )
    for kx in range(2):
        base_x = lev_base + h_stencil.lon_index[..., kx] * nlat_ext
        wx = h_stencil.lon_weights[..., kx : kx + 1]
        v0 = flat_src[base_x + h_stencil.lat_index[..., 0]]
        v1 = flat_src[base_x + h_stencil.lat_index[..., 1]]
        wy0 = h_stencil.lat_weights[..., 0:1]
        wy1 = h_stencil.lat_weights[..., 1:2]
        acc = acc + wx * (wy0 * v0 + wy1 * v1)
    return jnp.moveaxis(acc, -1, 0)




def _interp_2d_single(
    field: jnp.ndarray,
    grid: spherical_harmonic.Grid,
    lon: jnp.ndarray,
    sin_lat: jnp.ndarray,
    order: str,
    monotone: bool,
) -> jnp.ndarray:
    """Interpolate a 2-D or single-layer `[1, lon, lat]` field without `WhileOp`."""
    has_lead = field.ndim == 3
    f2d = field[0] if has_lead else field
    p_lon = lon[0] if has_lead else lon
    p_slat = sin_lat[0] if has_lead else sin_lat
    h_st, _, _ = _horizontal_stencil_fast(grid, p_lon, p_slat, order)
    res = semi_lagrangian._interpolate_horizontal(
        f2d, grid, h_st, order, "quasi_monotone" if monotone else None
    )
    return res[jnp.newaxis] if has_lead else res












def _departure_2d_fast(
    equation,
    velocities,
    dt: float,
    init_dep_2d: jnp.ndarray | None,
) -> jnp.ndarray:
    """Solve only the 2-D surface-pressure horizontal departure points."""
    grid = equation.coords.horizontal
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    u_mean = jnp.asarray(velocities.u_mean)
    v_mean = jnp.asarray(velocities.v_mean)
    arrival_2d = semi_lagrangian.lon_lat_to_cartesian(
        jnp.broadcast_to(lon_mesh, u_mean.shape),
        jnp.broadcast_to(sin_lat_mesh, u_mean.shape),
    )
    wind_2d = semi_lagrangian.cartesian_wind(
        u_mean, v_mean, lon_mesh, sin_lat_mesh
    )
    angular_dt = dt / grid.radius
    dep_2d = arrival_2d if init_dep_2d is None else init_dep_2d
    for _ in range(equation.departure_iterations):
        mid_2d = semi_lagrangian._normalize(0.5 * (arrival_2d + dep_2d))
        lon_2d, slat_2d = semi_lagrangian.cartesian_to_lon_sin_lat(mid_2d)
        h_st2, _, _ = _horizontal_stencil_fast(grid, lon_2d, slat_2d, "linear")
        w_mid2 = _bilinear_pack_2d(wind_2d, grid, h_st2)
        dep_2d = semi_lagrangian._normalize(arrival_2d - angular_dt * w_mid2)
    return dep_2d


def _prep_metal_transport_2d(
    equation,
    modal_state,
    nodal_tracers_dict: dict[str, jnp.ndarray],
    dep_2d_cart: jnp.ndarray,
    active_nodal_tracers: frozenset[str] | None,
):
    """Fused JAX prep before `dep_and_interp_3d_metal` (zero 3-D gathers)."""
    from jcm.dycore.dinosaur.tracer_mass_fixer import cell_air_mass

    grid = equation.coords.horizontal
    h_order = equation.interpolation_order
    mono_dyn = bool(equation.monotone_dynamics)

    do_local_fixer = bool(getattr(equation, "local_mass_fixer", False))
    fixed_names_cfg = getattr(equation, "mass_fixed_tracers", None)
    fixed_set = (
        set(equation.nodal_tracers)
        if fixed_names_cfg is None
        else set(fixed_names_cfg)
    )
    nodal_all = [n for n in equation.nodal_tracers if n in nodal_tracers_dict]
    if active_nodal_tracers is not None:
        nodal_active = [n for n in nodal_all if n in active_nodal_tracers]
    else:
        nodal_active = nodal_all
    conserved_active = (
        [n for n in nodal_active if n in fixed_set] if do_local_fixer else []
    )
    conserved_set = set(conserved_active)
    unconserved_active = [n for n in nodal_active if n not in conserved_set]
    modal_names = list(modal_state.tracers.keys())

    u, v = spherical_harmonic.vor_div_to_uv_nodal(
        grid, modal_state.vorticity, modal_state.divergence, clip=False
    )
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    wind_cart = semi_lagrangian.cartesian_wind(u, v, lon_mesh, sin_lat_mesh)
    t_var_nodal = grid.to_nodal(modal_state.temperature_variation)
    parts = [wind_cart, t_var_nodal[jnp.newaxis]]
    if modal_names:
        parts.append(
            jnp.stack([grid.to_nodal(modal_state.tracers[n]) for n in modal_names])
        )
    if unconserved_active:
        parts.append(
            jnp.stack([nodal_tracers_dict[n] for n in unconserved_active])
        )
    if conserved_active:
        parts.append(
            jnp.stack([nodal_tracers_dict[n] for n in conserved_active])
        )
    fields_all = jnp.concatenate(parts, axis=0)

    log_sp_nodal_in = grid.to_nodal(modal_state.log_surface_pressure)
    log_sp_nodal = log_sp_nodal_in
    if equation.terrain_smoothed_log_sp:
        correction = grid.to_nodal(
            primitive_equations._log_sp_terrain_correction_modal(equation)
        )
        log_sp_nodal = log_sp_nodal + correction
    dep2_lon, dep2_slat = semi_lagrangian.cartesian_to_lon_sin_lat(dep_2d_cart)
    log_sp_out = _interp_2d_single(
        log_sp_nodal, grid, dep2_lon, dep2_slat, h_order, mono_dyn
    )
    if equation.terrain_smoothed_log_sp:
        log_sp_out = log_sp_out - correction
    log_sp_modal = grid.clip_wavenumbers(grid.to_modal(log_sp_out))

    if conserved_active:
        m_in = cell_air_mass(equation.coords, log_sp_nodal_in)
        m_out = cell_air_mass(equation.coords, grid.to_nodal(log_sp_modal))
    else:
        m_in = None
        m_out = None

    return fields_all, log_sp_modal, m_in, m_out


def _prep_metal_transport_2d_dyn_only(
    equation,
    modal_state,
    dep_2d_cart: jnp.ndarray,
    *,
    need_mass: bool,
):
    """Fused JAX prep of only the dynamical/modal fields before MLX Stage 2."""
    from jcm.dycore.dinosaur.tracer_mass_fixer import cell_air_mass

    grid = equation.coords.horizontal
    h_order = equation.interpolation_order
    mono_dyn = bool(equation.monotone_dynamics)
    modal_names = list(modal_state.tracers.keys())

    u, v = spherical_harmonic.vor_div_to_uv_nodal(
        grid, modal_state.vorticity, modal_state.divergence, clip=False
    )
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    wind_cart = semi_lagrangian.cartesian_wind(u, v, lon_mesh, sin_lat_mesh)
    t_var_nodal = grid.to_nodal(modal_state.temperature_variation)
    parts = [wind_cart, t_var_nodal[jnp.newaxis]]
    if modal_names:
        parts.append(
            jnp.stack(
                [grid.to_nodal(modal_state.tracers[n]) for n in modal_names]
            )
        )
    fields_dyn = jnp.concatenate(parts, axis=0)

    log_sp_nodal_in = grid.to_nodal(modal_state.log_surface_pressure)
    log_sp_nodal = log_sp_nodal_in
    if equation.terrain_smoothed_log_sp:
        correction = grid.to_nodal(
            primitive_equations._log_sp_terrain_correction_modal(equation)
        )
        log_sp_nodal = log_sp_nodal + correction
    dep2_lon, dep2_slat = semi_lagrangian.cartesian_to_lon_sin_lat(dep_2d_cart)
    log_sp_out = _interp_2d_single(
        log_sp_nodal, grid, dep2_lon, dep2_slat, h_order, mono_dyn
    )
    if equation.terrain_smoothed_log_sp:
        log_sp_out = log_sp_out - correction
    log_sp_modal = grid.clip_wavenumbers(grid.to_modal(log_sp_out))

    if need_mass:
        m_in = cell_air_mass(equation.coords, log_sp_nodal_in)
        m_out = cell_air_mass(equation.coords, grid.to_nodal(log_sp_modal))
    else:
        m_in = None
        m_out = None

    return fields_dyn, log_sp_modal, m_in, m_out




def unsupported_reason(dycore, tracer_keys: tuple[str, ...]) -> str | None:
    """Return why the Metal step cannot advance ``dycore``, or ``None`` if it can.

    ``tracer_keys`` are the dynamics state's nodal tracers other than humidity.
    """
    from jcm.filters import MassConservingPositivity

    eq = dycore._primitive
    if not dycore.nodal_humidity:
        return "specific humidity is not transported on the grid (nodal_humidity is off)"
    if eq.interpolation_order != "cubic" or eq.vertical_interpolation_order != "cubic":
        return ("the semi-Lagrangian interpolation is not cubic in both the "
                "horizontal and the vertical")
    if not eq.monotone_tracers:
        return "the semi-Lagrangian tracer limiter (monotone_tracers) is off"
    if dycore.tracer_filter is not None and not isinstance(
            dycore.tracer_filter, MassConservingPositivity):
        return ("the tracer filter is not the mass-conserving positivity "
                "filter, the only one the kernels implement")
    if set(("specific_humidity", *tracer_keys)) != set(eq.nodal_tracers):
        return "the tracers of the state are not the dycore's nodal tracers"
    if (dycore._nodal_tracers and dycore._sl_options.get("mass_fixer", True)
            and not getattr(eq, "local_mass_fixer", False)):
        return ("the global tracer mass fixer is on without the local one, "
                "a combination the kernels do not implement")
    from dinosaur.scales import units

    specs = dycore._physics_specs
    dt = float(dycore._dt)
    nd_rate = float(specs.nondimensionalize(1.0 * units.dimensionless / units.second))
    if (abs(float(specs.nondimensionalize(1.0 * units.dimensionless)) - 1.0) > 1e-12
            or abs(float(specs.dimensionalize(1.0, units.dimensionless).m) - 1.0) > 1e-12
            or abs(dt * nd_rate - dycore.dt_seconds) > 1e-9
            or abs(dt - dycore.dt_seconds) > 1e-9):
        return "the dycore's nondimensionalisation scales dimensionless fields or the time step"
    return None


#: The bundles built for each dycore, as ``(configuration, {tracer_keys: bundle})``.
_BUNDLES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class _Configuration:
    """What :func:`_build` reads from a dycore, to tell whether a bundle is stale.

    The dycore replaces its primitive equations when the set of tracers or the
    transport scheme changes (its ``tracer_specs`` setter can do that after
    construction) and its filters when the frictional heating changes, and a
    bundle holds both. Nothing here keeps the dycore alive: the filters hold
    it, so they are not stored, and the primitive equations are held weakly.
    """

    def __init__(self, dycore) -> None:
        self.primitive = weakref.ref(dycore._primitive)
        self.tracer_filter = dycore.tracer_filter
        self.values = self._values(dycore)

    @staticmethod
    def _values(dycore) -> tuple:
        return (
            dycore._advection,
            tuple(dycore._nodal_tracers),
            tuple(dycore._unconserved_tracers()),
            bool(dycore.frictional_heating),
            float(dycore._dt),
            float(dycore.off_centering),
            dict(dycore._sl_options),
            dycore.diffusion,
        )

    def matches(self, dycore) -> bool:
        return (self.primitive() is dycore._primitive
                and self.tracer_filter is dycore.tracer_filter
                and self.values == self._values(dycore))


def step_bundle(dycore, tracer_keys: tuple[str, ...]):
    """Return the Metal step functions of ``dycore``, built once per configuration.

    ``tracer_keys`` are the nodal tracers of the dynamics state other than
    humidity, in state order. The dycore must pass :func:`unsupported_reason`.
    """
    tracer_keys = tuple(tracer_keys)
    cached = _BUNDLES.get(dycore)
    if cached is None or not cached[0].matches(dycore):
        cached = (_Configuration(dycore), {})
        _BUNDLES[dycore] = cached
    bundles = cached[1]
    if tracer_keys not in bundles:
        reason = unsupported_reason(dycore, tracer_keys)
        if reason is not None:
            raise ValueError(f"the Metal dycore step cannot advance this dycore: {reason}")
        bundles[tracer_keys] = _build(dycore, tracer_keys)
    return bundles[tracer_keys]


def _build(dycore, tracer_keys: tuple[str, ...]):
    """Build the step functions; see :func:`step_bundle`."""
    from jcm.dycore.dinosaur.log_pressure_interpolation import (
        _LogPressureVerticalInterpolation,
    )
    from jcm.filters import MassConservingPositivity

    # The functions below outlive this call and read the dycore when they are
    # traced; a weak reference lets the dycore go while a bundle is cached.
    dycore = weakref.proxy(dycore)
    eq = dycore._primitive
    has_mcp = isinstance(dycore.tracer_filter, MassConservingPositivity)
    canon_names = ("specific_humidity",) + tuple(tracer_keys)
    nodal_set = frozenset(eq.nodal_tracers)

    do_lf = bool(getattr(eq, "local_mass_fixer", False))
    do_global_fixer = bool(
        dycore._nodal_tracers and dycore._sl_options.get("mass_fixer", True)
    )
    dt = float(dycore._dt)

    alpha = (0.5 + dycore.off_centering) * dt
    beta = (0.5 - dycore.off_centering) * dt
    grid = eq.coords.horizontal
    lon_mesh, sin_lat_mesh = grid.nodal_mesh

    raw_v_nodes = (
        eq._reference_vertical_nodes
        if hasattr(eq, "_reference_vertical_nodes")
        else eq._vertical_nodes
    )
    raw_centers_np = np.asarray(raw_v_nodes.centers)
    raw_boundaries_np = np.asarray(raw_v_nodes.boundaries)
    use_log_p = isinstance(eq, _LogPressureVerticalInterpolation)

    _, v_nodes = eq._tracer_interpolation_geometry(
        primitive_equations.PrimitiveDeparturePoints(
            full=semi_lagrangian.DeparturePoints(
                cartesian=jnp.ones((3, 1)), sigma=jnp.ones((1,))
            ),
            horizontal=semi_lagrangian.DeparturePoints(
                cartesian=jnp.ones((3, 1)), sigma=None
            ),
        )
    )
    interp_centers_np = np.asarray(v_nodes.centers)
    mono_dyn = bool(eq.monotone_dynamics)
    ref_np = np.asarray(eq.reference_temperature) if mono_dyn else None
    t_ref_ch = 3 if mono_dyn else -1
    n_unlim = 0 if mono_dyn else 4
    dep_iters = int(eq.departure_iterations)

    coupled = frozenset(
        k for k in (eq.humidity_key, *(eq.cloud_keys or ())) if k is not None
    )
    coupled_names = tuple(n for n in canon_names if n in coupled)
    quad_w = jnp.asarray(dycore.coords.horizontal.quadrature_weights)
    tmap = jax.tree_util.tree_map

    fixed_cfg = getattr(eq, "mass_fixed_tracers", None)
    fixed_set = set(eq.nodal_tracers) if fixed_cfg is None else set(fixed_cfg)
    nodal_all = [n for n in eq.nodal_tracers if n in nodal_set]
    conserved_active = [n for n in nodal_all if n in fixed_set] if do_lf else []
    conserved_set = set(conserved_active)
    unconserved_active = [n for n in nodal_all if n not in conserved_set]
    stage2_names = tuple(unconserved_active + conserved_active)
    s2_map = {n: i for i, n in enumerate(stage2_names)}
    canon_to_stage2_perm = tuple(s2_map[n] for n in canon_names)

    n_nl1_list_uncons = [
        n
        for n in nodal_all
        if (n in coupled) and not (do_lf and (n in fixed_set))
    ]
    n_nl1 = 4 + len(n_nl1_list_uncons)
    n_nl2 = 4 + len(unconserved_active)
    need_stage2_mass = bool(conserved_active)
    need_w_new = bool(do_global_fixer and conserved_active)
    rot_rate_val = eq._planetary_rotation_rate

    use_fast_hybrid = (
        isinstance(eq, primitive_equations.PrimitiveEquationsHybrid)
        and grid.spmd_mesh is None
    )
    use_2d_mass = bool(use_fast_hybrid and need_stage2_mass)
    mass_meta_mx = (
        _sl_metal.build_mass_meta_mlx(dycore.coords) if use_2d_mass else None
    )
    if use_fast_hybrid:
        sht_fwd = grid.spherical_harmonics.transform
        sht_inv = grid.spherical_harmonics.inverse_transform
        nlev_h = eq.nondim_levels.layers
        levels_h = eq.nondim_levels
        tril_inc = jnp.tril(jnp.ones((nlev_h, nlev_h), dtype=jnp.float32))
        triu_exc = jnp.triu(jnp.ones((nlev_h, nlev_h), dtype=jnp.float32), k=1)
        a_bnd = jnp.asarray(levels_h.a_boundaries, dtype=jnp.float32)[
            :, None, None
        ]
        b_bnd = jnp.asarray(levels_h.b_boundaries, dtype=jnp.float32)[
            :, None, None
        ]
        da_lvl = jnp.asarray(levels_h.pressure_thickness, dtype=jnp.float32)[
            :, None, None
        ]
        db_lvl = jnp.asarray(levels_h.sigma_thickness, dtype=jnp.float32)[
            :, None, None
        ]
        db_1d = jnp.asarray(levels_h.sigma_thickness, dtype=jnp.float32)
        delta_nodes = jnp.asarray(
            np.diff(eq._reference_vertical_nodes.centers), dtype=jnp.float32
        )[:, None, None]
        sec2_lat = jnp.asarray(
            eq.nondim_coords.horizontal.sec2_lat, dtype=jnp.float32
        )
        inv_cos_lat = jnp.asarray(1.0 / grid.cos_lat, dtype=jnp.float32)
        coriolis_p = (
            jnp.asarray(eq.coriolis_parameter, dtype=jnp.float32)
            if eq.coriolis_mode == "explicit"
            else None
        )
        t_ref_3d = jnp.asarray(eq.T_ref, dtype=jnp.float32)
        non_uniform_t_ref = np.unique(np.asarray(eq.T_ref).ravel()).size > 1
        r_dry = np.float32(eq.physics_specs.R)
        kappa_h = np.float32(eq.physics_specs.kappa)
        inv_ps_ref = np.float32(1.0 / float(eq.p_s_ref))
        rv_m1 = np.float32(eq.physics_specs.R_vapor / eq.physics_specs.R - 1.0)
        cpv_m1 = np.float32(
            eq.physics_specs.Cp_vapor / eq.physics_specs.Cp - 1.0
        )
        orog_tend_m = jnp.asarray(eq.orography_tendency(), dtype=jnp.float32)
        pgf_ref_lin = jnp.asarray(
            primitive_equations._get_pgf_lps_coefficient_numpy(
                eq.reference_temperature,
                eq.p_s_ref,
                levels_h,
                eq.physics_specs.R,
            ),
            dtype=jnp.float32,
        )[:, None, None]
        geo_w_lin = jnp.asarray(
            primitive_equations.get_geopotential_weights_hybrid(
                levels_h, eq.physics_specs.R, p_s_ref=eq.p_s_ref
            ),
            dtype=jnp.float32,
        )
        has_terr_smooth = bool(eq.terrain_smoothed_log_sp)
        if has_terr_smooth:
            terr_corr_m = primitive_equations._log_sp_terrain_correction_modal(
                eq
            )
            nodal_terr_corr = jnp.asarray(
                grid.to_nodal(terr_corr_m), dtype=jnp.float32
            )
            tg_u_m, tg_v_m = grid.cos_lat_grad(terr_corr_m, clip=False)
            tg_nodal = sht_inv(
                jnp.stack(
                    [
                        jnp.squeeze(tg_u_m) if tg_u_m.ndim == 3 else tg_u_m,
                        jnp.squeeze(tg_v_m) if tg_v_m.ndim == 3 else tg_v_m,
                    ],
                    axis=0,
                )
            )
            terr_grad_u_n = tg_nodal[0:1]
            terr_grad_v_n = tg_nodal[1:2]
        else:
            nodal_terr_corr = None
            terr_grad_u_n = None
            terr_grad_v_n = None

        inv_alpha_f32 = jnp.asarray(
            np.linalg.inv(
                primitive_equations._get_implicit_term_matrix_hybrid(
                    alpha,
                    eq.nondim_coords,
                    eq.reference_temperature,
                    eq.physics_specs.kappa,
                    eq.physics_specs.R,
                    eq.p_s_ref,
                )
            ),
            dtype=jnp.float32,
        )
        hum_key = eq.humidity_key
        cld_keys_h = tuple(
            k for k in (eq.cloud_keys or ()) if k in coupled_names
        )
        has_q_h = hum_key is not None and hum_key in coupled_names
        has_qc_h = len(cld_keys_h) > 0

        def _fast_implicit_inv(st_m):
            vec_m = jnp.concatenate(
                [
                    st_m.divergence,
                    st_m.temperature_variation,
                    st_m.log_surface_pressure,
                ],
                axis=0,
            )
            inv_out = jnp.einsum("lgh,hml->gml", inv_alpha_f32, vec_m)
            return primitive_equations.State(
                st_m.vorticity,
                inv_out[:nlev_h],
                inv_out[nlev_h : 2 * nlev_h],
                inv_out[2 * nlev_h :],
                tracers={},
                sim_time=st_m.sim_time,
            )

        def _fast_nonadv_and_vel(st_m, q_m, qcond_m):
            u_cos_m, v_cos_m = spherical_harmonic.get_cos_lat_vector(
                st_m.vorticity, st_m.divergence, grid, clip=False
            )
            grad_lps_u_m, grad_lps_v_m = grid.cos_lat_grad(
                st_m.log_surface_pressure, clip=False
            )
            m3_list = [
                st_m.divergence,
                st_m.temperature_variation,
                u_cos_m,
                v_cos_m,
            ]
            if has_q_h:
                m3_list.append(q_m)
            if has_qc_h:
                m3_list.append(qcond_m)
            n_3d_blocks = len(m3_list)
            n_3d_layers = n_3d_blocks * nlev_h
            n_all = sht_inv(
                jnp.concatenate(
                    [*m3_list, st_m.log_surface_pressure, grad_lps_u_m, grad_lps_v_m],
                    axis=0,
                )
            )
            n3 = n_all[:n_3d_layers].reshape(
                n_3d_blocks, nlev_h, n_all.shape[1], n_all.shape[2]
            )
            n2 = n_all[n_3d_layers:]
            div_n, t_var_n, u_cos_n, v_cos_n = n3[0], n3[1], n3[2], n3[3]
            pos_c = 4
            q_n = n3[pos_c] if has_q_h else None
            pos_c += int(has_q_h)
            qcond_n = n3[pos_c] if has_qc_h else None

            sp_n = jnp.exp(n2[0:1])
            grad_lps_u_n = n2[1:2]
            grad_lps_v_n = n2[2:3]

            p_half = a_bnd + b_bnd * sp_n
            dp = p_half[1:] - p_half[:-1]
            p_lo = jnp.maximum(p_half[:-1], 1e-6 * sp_n)
            p_hi = jnp.maximum(p_half[1:], 1e-6 * sp_n)
            log_p_rat = jnp.log(p_hi / p_lo)
            alpha_k = 1.0 - (p_half[:-1] / dp) * log_p_rat

            udg = (u_cos_n * grad_lps_u_n + v_cos_n * grad_lps_v_n) * sec2_lat
            d_k = dp * div_n + db_lvl * sp_n * udg
            sum_d = jnp.sum(d_k, axis=0, keepdims=True)
            cum_d = jnp.einsum("ij,jxy->ixy", tril_inc, d_k)
            mass_flux_full = (
                -jnp.pad(cum_d, ((1, 0), (0, 0), (0, 0))) + b_bnd * sum_d
            )

            u_vel = u_cos_n * inv_cos_lat
            v_vel = v_cos_n * inv_cos_lat
            p_centers = 0.5 * (p_half[1:] + p_half[:-1])
            interior_rate = (
                mass_flux_full[1:-1]
                * delta_nodes
                / (p_centers[1:] - p_centers[:-1])
            )
            sigma_dot = jnp.pad(interior_rate, ((1, 1), (0, 0), (0, 0)))
            u_mean = jnp.einsum("h,hml->ml", db_1d, u_vel)[jnp.newaxis, ...]
            v_mean = jnp.einsum("h,hml->ml", db_1d, v_vel)[jnp.newaxis, ...]
            vel = primitive_equations.NodalVelocities(
                u=u_vel,
                v=v_vel,
                sigma_dot=sigma_dot,
                u_mean=u_mean,
                v_mean=v_mean,
            )

            if coriolis_p is not None:
                nodal_vor_u = -v_cos_n * coriolis_p * sec2_lat
                nodal_vor_v = u_cos_n * coriolis_p * sec2_lat
            else:
                nodal_vor_u = 0.0
                nodal_vor_v = 0.0

            full_t = t_ref_3d + t_var_n
            tv_adj = 1.0
            if has_q_h:
                tv_adj = tv_adj + rv_m1 * q_n
            if has_qc_h:
                tv_adj = tv_adj - qcond_n
            dp_safe = jnp.maximum(dp, 1e-6 * sp_n)
            vert_w_psg = log_p_rat * b_bnd[:-1] + alpha_k * db_lvl
            pgf_coeff = (
                (r_dry * full_t / dp_safe) * vert_w_psg * sp_n * tv_adj
                - pgf_ref_lin
            )
            comb_u_n = nodal_vor_u + pgf_coeff * grad_lps_u_n * sec2_lat
            comb_v_n = nodal_vor_v + pgf_coeff * grad_lps_v_n * sec2_lat

            tv_full = full_t * tv_adj
            wt_tv = tv_full * log_p_rat
            geo_diff_full_n = r_dry * (
                jnp.einsum("ij,jxy->ixy", triu_exc, wt_tv) + alpha_k * tv_full
            )

            dT_ref_n = (
                eq._vertical_tendency(
                    mass_flux_full, t_ref_3d, pressure_thickness=dp
                )
                if non_uniform_t_ref
                else 0.0
            )
            v_dot_grad_ln_p = udg * sp_n * vert_w_psg / dp
            omega_over_p = (
                v_dot_grad_ln_p
                - (log_p_rat * (cum_d - d_k) + alpha_k * d_k) / dp
            )
            t_moist = (
                full_t * ((1.0 + rv_m1 * q_n) / (1.0 + cpv_m1 * q_n))
                if has_q_h
                else full_t
            )
            dT_dt_n = dT_ref_n + kappa_h * t_moist * omega_over_p

            log_sp_res_n = -jnp.sum(
                div_n * da_lvl * (1.0 / sp_n - inv_ps_ref), axis=0
            )
            if has_terr_smooth:
                u_dot_terr = (
                    u_cos_n * terr_grad_u_n + v_cos_n * terr_grad_v_n
                ) * sec2_lat
                terr_mean_n = jnp.einsum("h,hml->ml", db_1d, u_dot_terr)
                lps_rhs_n = (log_sp_res_n + terr_mean_n)[jnp.newaxis, ...]
            else:
                lps_rhs_n = log_sp_res_n[jnp.newaxis, ...]

            m_all_fwd = sht_fwd(
                jnp.concatenate(
                    [comb_u_n, comb_v_n, dT_dt_n, geo_diff_full_n, lps_rhs_n],
                    axis=0,
                )
            )
            m_out3 = m_all_fwd[: 4 * nlev_h].reshape(
                4, nlev_h, m_all_fwd.shape[1], m_all_fwd.shape[2]
            )
            lps_dot = m_all_fwd[4 * nlev_h :]
            vor_dot = -grid.curl_cos_lat((m_out3[0], m_out3[1]), clip=False)
            div_dot = -grid.div_cos_lat((m_out3[0], m_out3[1]), clip=False)
            geo_lin_m = jnp.einsum(
                "gh,hml->gml", geo_w_lin, st_m.temperature_variation
            )
            geo_res_m = -grid.laplacian(m_out3[3] - geo_lin_m)
            t_var_dot = m_out3[2] + eq._implicit_temperature_complement(st_m)
            n_m = grid.clip_wavenumbers(
                primitive_equations.State(
                    vorticity=vor_dot,
                    divergence=div_dot + orog_tend_m + geo_res_m,
                    temperature_variation=t_var_dot,
                    log_surface_pressure=lps_dot,
                    tracers={},
                    sim_time=None if st_m.sim_time is None else 1.0,
                )
            )
            return n_m, vel, dp, t_var_n, sp_n[0]

        def _fast_prep_transport(bkt_m, nodal_dict, dep2d, active_set, dyn_only: bool):
            from jcm.dycore.dinosaur.tracer_mass_fixer import cell_air_mass

            u_cos_b, v_cos_b = spherical_harmonic.get_cos_lat_vector(
                bkt_m.vorticity, bkt_m.divergence, grid, clip=False
            )
            n_b_all = sht_inv(
                jnp.concatenate(
                    [
                        u_cos_b,
                        v_cos_b,
                        bkt_m.temperature_variation,
                        bkt_m.log_surface_pressure,
                    ],
                    axis=0,
                )
            )
            n3_b = n_b_all[: 3 * nlev_h].reshape(
                3, nlev_h, n_b_all.shape[1], n_b_all.shape[2]
            )
            lps_in_n = n_b_all[3 * nlev_h :]
            u_b = n3_b[0] * inv_cos_lat
            v_b = n3_b[1] * inv_cos_lat
            wind_cart = semi_lagrangian.cartesian_wind(
                u_b, v_b, lon_mesh, sin_lat_mesh
            )
            parts = [wind_cart, n3_b[2:3]]
            if not dyn_only:
                n_act = [n for n in nodal_all if n in active_set]
                cons_a = [n for n in n_act if n in fixed_set] if do_lf else []
                uncons_a = [n for n in n_act if n not in set(cons_a)]
                if uncons_a:
                    parts.append(jnp.stack([nodal_dict[n] for n in uncons_a]))
                if cons_a:
                    parts.append(jnp.stack([nodal_dict[n] for n in cons_a]))
                want_m = bool(cons_a)
            else:
                want_m = need_stage2_mass
            fields_out = jnp.concatenate(parts, axis=0)

            lps_tr = (
                (lps_in_n + nodal_terr_corr) if has_terr_smooth else lps_in_n
            )
            dep2_lon, dep2_slat = semi_lagrangian.cartesian_to_lon_sin_lat(
                dep2d
            )
            lps_out = _interp_2d_single(
                lps_tr,
                grid,
                dep2_lon,
                dep2_slat,
                eq.interpolation_order,
                mono_dyn,
            )
            if has_terr_smooth:
                lps_out = lps_out - nodal_terr_corr
            lps_modal = grid.clip_wavenumbers(sht_fwd(lps_out))
            if want_m:
                if use_2d_mass:
                    m_in = jnp.exp(lps_in_n[0])
                    m_out = jnp.exp(sht_inv(lps_modal)[0])
                else:
                    m_in = cell_air_mass(eq.coords, lps_in_n)
                    m_out = cell_air_mass(eq.coords, sht_inv(lps_modal))
            else:
                m_in = None
                m_out = None
            return fields_out, lps_modal, m_in, m_out

    @partial(jax.jit, static_argnames=("want_post_temp",))
    def pre_stage1_fn(
        state_m,
        u_tend,
        v_tend,
        t_tend,
        coupled_x0_tup: tuple[jax.Array, ...],
        want_post_temp: bool,
    ):
        coupled_nodal = {
            nm: coupled_x0_tup[i] for i, nm in enumerate(coupled_names)
        }
        if use_fast_hybrid:
            fwd_list = [u_tend * inv_cos_lat, v_tend * inv_cos_lat, t_tend]
            if has_q_h:
                fwd_list.append(coupled_nodal[hum_key])
            if has_qc_h:
                qc_sum = coupled_nodal[cld_keys_h[0]]
                for ck in cld_keys_h[1:]:
                    qc_sum = qc_sum + coupled_nodal[ck]
                fwd_list.append(qc_sum)
            m_in = sht_fwd(jnp.stack(fwd_list, axis=0))
            vor_t = grid.curl_cos_lat((m_in[0], m_in[1]), clip=True)
            div_t = grid.div_cos_lat((m_in[0], m_in[1]), clip=True)
            t_t = m_in[2]
            pos_m = 3
            q_m0 = m_in[pos_m] if has_q_h else None
            pos_m += int(has_q_h)
            qc_m0 = m_in[pos_m] if has_qc_h else None

            dyn_tend_m = primitive_equations.State(
                vor_t,
                div_t,
                t_t,
                jnp.zeros_like(t_t[:1, ...]),
                sim_time=0.0,
                tracers={},
            )
            x0_m = state_m + dycore._dt * dyn_tend_m
            n0_m, v0, dp0, t_var0_n, sp0_2d = _fast_nonadv_and_vel(
                x0_m, q_m0, qc_m0
            )
            w_ref = (
                (sp0_2d if use_2d_mass else (dp0 * quad_w))
                if need_w_new
                else None
            )
            l0_m = eq.implicit_terms(x0_m)
            wind0_3d = semi_lagrangian.cartesian_wind(
                v0.u, v0.v, lon_mesh, sin_lat_mesh
            )
            dep1_2d = _departure_2d_fast(eq, v0, dt, None)
            bkt1_m = tmap(
                lambda x, lin, n: x + beta * lin + dt * n, x0_m, l0_m, n0_m
            )
            bkt2_m = tmap(
                lambda x, lin, n: x + beta * (lin + n), x0_m, l0_m, n0_m
            )
            prep1 = _fast_prep_transport(
                bkt1_m, coupled_nodal, dep1_2d, coupled, dyn_only=False
            )
            post_temp_col = (
                (t_var0_n + t_ref_3d).reshape(u_tend.shape[0], -1)
                if want_post_temp
                else None
            )
            return (
                w_ref,
                coupled_nodal,
                v0,
                wind0_3d,
                dep1_2d,
                bkt1_m,
                bkt2_m,
                prep1,
                post_temp_col,
            )
        vor_t, div_t = spherical_harmonic.uv_nodal_to_vor_div_modal(
            grid, u_tend, v_tend
        )
        t_t = grid.to_modal(t_tend)
        dyn_tend_m = primitive_equations.State(
            vor_t,
            div_t,
            t_t,
            jnp.zeros_like(t_t[:1, ...]),
            sim_time=0.0,
            tracers={},
        )
        x0_m = state_m + dycore._dt * dyn_tend_m
        w_ref = (
            dycore._nodal_tracer_column_weight(x0_m) * quad_w
            if need_w_new
            else None
        )
        x0_for_n = x0_m.replace(tracers=coupled_nodal)
        n0_m = eq.nonadvective_terms(x0_for_n).replace(tracers={})
        l0_m = eq.implicit_terms(x0_m)
        v0 = eq.nodal_velocities(x0_m)
        wind0_3d = semi_lagrangian.cartesian_wind(
            v0.u, v0.v, lon_mesh, sin_lat_mesh
        )
        dep1_2d = _departure_2d_fast(eq, v0, dt, None)
        bkt1_m = tmap(
            lambda x, lin, n: x + beta * lin + dt * n, x0_m, l0_m, n0_m
        )
        bkt2_m = tmap(
            lambda x, lin, n: x + beta * (lin + n), x0_m, l0_m, n0_m
        )
        prep1 = _prep_metal_transport_2d(
            eq, bkt1_m, coupled_nodal, dep1_2d, coupled
        )
        post_temp_col = (
            (
                grid.to_nodal(x0_m.temperature_variation)
                + eq.reference_temperature[:, jnp.newaxis, jnp.newaxis]
            ).reshape(u_tend.shape[0], -1)
            if want_post_temp
            else None
        )
        return (
            w_ref,
            coupled_nodal,
            v0,
            wind0_3d,
            dep1_2d,
            bkt1_m,
            bkt2_m,
            prep1,
            post_temp_col,
        )

    @jax.jit
    def mid_stage_fn(
        coupled_nodal, v0, dep1_2d, bkt1_m, bkt2_m, lps1, proj1
    ):
        if use_fast_hybrid:
            n_act1 = [n for n in nodal_all if n in coupled]
            cons_1 = [n for n in n_act1 if n in fixed_set] if do_lf else []
            uncons_1 = [n for n in n_act1 if n not in set(cons_1)]
            tr1_nodal = {}
            off1 = 3
            for i, n in enumerate(uncons_1):
                tr1_nodal[n] = proj1[off1 + i]
            off1 += len(uncons_1)
            for i, n in enumerate(cons_1):
                tr1_nodal[n] = proj1[off1 + i]

            fwd1 = [proj1[0], proj1[1], proj1[2]]
            if has_q_h:
                fwd1.append(tr1_nodal[hum_key])
            if has_qc_h:
                qcs1 = tr1_nodal[cld_keys_h[0]]
                for ck in cld_keys_h[1:]:
                    qcs1 = qcs1 + tr1_nodal[ck]
                fwd1.append(qcs1)
            m1_all = sht_fwd(jnp.stack(fwd1, axis=0))
            vor1 = grid.curl_cos_lat((m1_all[0], m1_all[1]), clip=False)
            div1 = grid.div_cos_lat((m1_all[0], m1_all[1]), clip=False)
            tr1_m = grid.clip_wavenumbers(
                primitive_equations.State(
                    vorticity=vor1,
                    divergence=div1,
                    temperature_variation=m1_all[2],
                    log_surface_pressure=lps1,
                    tracers={},
                    sim_time=bkt1_m.sim_time,
                )
            )
            pm1 = 3
            q_ms = m1_all[pm1] if has_q_h else None
            pm1 += int(has_q_h)
            qc_ms = m1_all[pm1] if has_qc_h else None

            x_star_m = _fast_implicit_inv(tr1_m)
            n_star_m, v_star, _, _, _ = _fast_nonadv_and_vel(
                x_star_m, q_ms, qc_ms
            )
            v_mid = tmap(lambda a, b: 0.5 * (a + b), v0, v_star)
            wind_mid_3d = semi_lagrangian.cartesian_wind(
                v_mid.u, v_mid.v, lon_mesh, sin_lat_mesh
            )
            dep2_2d = _departure_2d_fast(eq, v_mid, dt, dep1_2d)
            prep2_dyn = _fast_prep_transport(
                bkt2_m, {}, dep2_2d, None, dyn_only=True
            )
            return n_star_m, wind_mid_3d, v_mid.sigma_dot, prep2_dyn

        n_act1 = [n for n in nodal_all if n in coupled]
        cons_1 = [n for n in n_act1 if n in fixed_set] if do_lf else []
        uncons_1 = [n for n in n_act1 if n not in set(cons_1)]
        tr1_nodal = {
            n: coupled_nodal[n] for n in coupled_nodal if n not in coupled
        }
        off1 = 3
        for i, n in enumerate(uncons_1):
            tr1_nodal[n] = proj1[off1 + i]
        off1 += len(uncons_1)
        for i, n in enumerate(cons_1):
            tr1_nodal[n] = proj1[off1 + i]
        vor1, div1 = spherical_harmonic.uv_nodal_to_vor_div_modal(
            grid, proj1[0], proj1[1], clip=False
        )
        tr1_m = grid.clip_wavenumbers(
            primitive_equations.State(
                vorticity=vor1,
                divergence=div1,
                temperature_variation=grid.to_modal(proj1[2]),
                log_surface_pressure=lps1,
                tracers={},
                sim_time=bkt1_m.sim_time,
            )
        )
        x_star_m = eq.implicit_inverse(tr1_m, alpha)
        v_star = eq.nodal_velocities(x_star_m)
        v_mid = tmap(lambda a, b: 0.5 * (a + b), v0, v_star)
        wind_mid_3d = semi_lagrangian.cartesian_wind(
            v_mid.u, v_mid.v, lon_mesh, sin_lat_mesh
        )
        dep2_2d = _departure_2d_fast(eq, v_mid, dt, dep1_2d)
        x_star_for_n = x_star_m.replace(tracers=tr1_nodal)
        n_star_m = eq.nonadvective_terms(x_star_for_n).replace(tracers={})
        prep2_dyn = _prep_metal_transport_2d_dyn_only(
            eq, bkt2_m, dep2_2d, need_mass=need_stage2_mass
        )
        return n_star_m, wind_mid_3d, v_mid.sigma_dot, prep2_dyn

    @jax.jit
    def post_stage2_fn(state_in_m, bkt2_m, n_star_m, lps2, proj2_dyn):
        if use_fast_hybrid:
            m2_all = sht_fwd(proj2_dyn)
            vorticity = grid.curl_cos_lat((m2_all[0], m2_all[1]), clip=False)
            divergence = grid.div_cos_lat((m2_all[0], m2_all[1]), clip=False)
            tr2_m = grid.clip_wavenumbers(
                primitive_equations.State(
                    vorticity=vorticity,
                    divergence=divergence,
                    temperature_variation=m2_all[2],
                    log_surface_pressure=lps2,
                    tracers={},
                    sim_time=bkt2_m.sim_time,
                )
            )
            combined_m = tmap(lambda t, n: t + alpha * n, tr2_m, n_star_m)
            next_m = _fast_implicit_inv(combined_m)
            for f in dycore._filters:
                next_m = f(state_in_m, next_m)
            if use_2d_mass:
                sp_new = (
                    jnp.exp(sht_inv(next_m.log_surface_pressure)[0])
                    if (need_w_new or has_mcp)
                    else None
                )
                w_new = sp_new if need_w_new else None
                dp_new = sp_new if has_mcp else None
            else:
                dp_new = (
                    (
                        da_lvl
                        + db_lvl * jnp.exp(sht_inv(next_m.log_surface_pressure))
                    )
                    if (need_w_new or has_mcp)
                    else None
                )
                w_new = (dp_new * quad_w) if need_w_new else None
            return next_m, w_new, dp_new

        vorticity, divergence = spherical_harmonic.uv_nodal_to_vor_div_modal(
            grid, proj2_dyn[0], proj2_dyn[1], clip=False
        )
        t_var_out = proj2_dyn[2]
        tr2_m = primitive_equations.State(
            vorticity=vorticity,
            divergence=divergence,
            temperature_variation=grid.to_modal(t_var_out),
            log_surface_pressure=lps2,
            tracers={},
            sim_time=bkt2_m.sim_time,
        )
        tr2_m = grid.clip_wavenumbers(tr2_m)
        combined_m = tmap(lambda t, n: t + alpha * n, tr2_m, n_star_m)
        next_m = eq.implicit_inverse(combined_m, alpha)
        for f in dycore._filters:
            next_m = f(state_in_m, next_m)
        dp_new = (
            dycore._nodal_tracer_column_weight(next_m)
            if (need_w_new or has_mcp)
            else None
        )
        w_new = (dp_new * quad_w) if need_w_new else None
        return next_m, w_new, dp_new

    @jax.jit
    def column_weight_fn(state_in_m):
        return dycore._nodal_tracer_column_weight(state_in_m)

    def step_mlx(
        state_m,
        u_tend,
        v_tend,
        t_tend,
        x0_stage2_mx,
        coupled_x0_tup: tuple[jax.Array, ...],
        *,
        want_post_temp: bool,
    ):
        (
            w_ref,
            coupled_nodal,
            v0,
            wind0_3d,
            dep1_2d,
            bkt1_m,
            bkt2_m,
            prep1,
            post_temp_col,
        ) = pre_stage1_fn(
            state_m, u_tend, v_tend, t_tend, coupled_x0_tup, want_post_temp
        )
        f1, lps1, min1, mout1 = prep1
        proj1, _, dc1_mx, ds1_mx, _ = _sl_metal.dep_and_interp_3d_metal(
            f1,
            wind0_3d,
            v0.sigma_dot,
            grid,
            dt=dt,
            iterations=dep_iters,
            raw_centers_np=raw_centers_np,
            raw_boundaries_np=raw_boundaries_np,
            interp_centers_np=interp_centers_np,
            use_log_p=use_log_p,
            n_unlim=n_unlim,
            n_nolow=n_nl1,
            ref_temp_np=ref_np,
            t_ref_channel=t_ref_ch,
            m_in_jax=min1,
            m_out_jax=mout1,
            want_raw_dep_mx=True,
            project_wind=True,
            planetary_rotation_rate=rot_rate_val,
            scale_inv_cos_lat=use_fast_hybrid,
            mass_meta_mx=mass_meta_mx,
        )
        n_star_m, wind_mid_3d, sdot_mid, prep2_dyn = mid_stage_fn(
            coupled_nodal, v0, dep1_2d, bkt1_m, bkt2_m, lps1, proj1
        )
        f2_dyn, lps2, min2, mout2 = prep2_dyn
        (
            proj2_dyn,
            _,
            combined_mx,
            _,
            glob_tar_mx,
        ) = _sl_metal.dep_and_interp_3d_metal(
            f2_dyn,
            wind_mid_3d,
            sdot_mid,
            grid,
            dt=dt,
            iterations=dep_iters,
            raw_centers_np=raw_centers_np,
            raw_boundaries_np=raw_boundaries_np,
            interp_centers_np=interp_centers_np,
            use_log_p=use_log_p,
            n_unlim=n_unlim,
            n_nolow=n_nl2,
            ref_temp_np=ref_np,
            t_ref_channel=t_ref_ch,
            m_in_jax=min2,
            m_out_jax=mout2,
            w_ref_jax=w_ref,
            init_dep_cart_mx=dc1_mx,
            init_dep_sig_mx=ds1_mx,
            want_raw_dep_mx=False,
            nodal_fields_mx=x0_stage2_mx,
            return_combined_mx=True,
            project_wind=True,
            planetary_rotation_rate=rot_rate_val,
            scale_inv_cos_lat=use_fast_hybrid,
            mass_meta_mx=mass_meta_mx,
            return_bc_pack=use_2d_mass,
        )
        next_m, w_new, dp_new = post_stage2_fn(
            state_m, bkt2_m, n_star_m, lps2, proj2_dyn
        )
        return next_m, w_new, dp_new, combined_mx, glob_tar_mx, post_temp_col

    return {
        "canon_names": canon_names,
        "coupled_names": coupled_names,
        "canon_to_stage2_perm": canon_to_stage2_perm,
        "has_mcp": has_mcp,
        "n_dyn": 4,
        "n_nolow": n_nl2,
        "step_mlx": step_mlx,
        "column_weight_fn": column_weight_fn,
    }
