"""A small synthetic world on which every term of jcm's ``t63-echam-jam`` acts.

The parity check runs each Metal kernel on this world and compares the result
with jcm's own, so a field that is zero or uniform everywhere is a kernel that
is not tested. The world therefore has continents and an ocean, high mountains
with sub-grid orography statistics, sea ice and snow, deserts, a warm-pool
regime of deep convection, stratiform liquid, mixed-phase and ice cloud,
precipitation, day and night, and clean and polluted air.

Everything is made up from smooth analytic functions plus fixed-seed noise, so
the world needs nothing but the installed packages: no network and no data
files. The ranges follow the real products of the data mirror (ECHAM T63
boundary files, HAMMOZ emission, oxidant and dust files, CEDS and GFED emission
magnitudes); a comment gives the source of a number that is not obvious.

The model is the packaged ``t63-echam-jam`` configuration composed with Hydra
and built by jcm's own builders, on a T21 grid with the 47 ECHAM hybrid levels,
semi-Lagrangian transport and float32. The files the configuration would read
are replaced by arrays of the same layout, which go through the readers jcm's
own forcing goes through (``ForcingData.from_dataset``, ``read_oxidant_vmr``
and so on), so the forcing has the structure of jcm's. The world is spun up
with :meth:`jcm.model.Model.run`, jcm's own loop.

``tests/test_world.py`` runs the composition on the world and requires every
term that has a mirror, and every branch it lists, to be active. One branch
stays idle (:data:`IDLE_BRANCHES`): snow from convective precipitation
reaching the surface. Convection over air below freezing stays shallow on this
grid (the cold-air outbreaks of the world give shallow plumes, which do not
precipitate), and deep plumes need a warm moist boundary layer whose freezing
level lies above the ground, so their precipitation melts before it lands.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib.metadata
import logging
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

#: The packaged recipe the world follows.
CONFIGURATION = "t63-echam-jam"

#: Spectral truncation of the world. T21 (64 x 32 points) is the coarsest grid
#: the dynamical core accepts.
TRUNCATION = 21

#: Start of the spin-up. Mid-January puts snow on the northern land, the Arctic
#: sea ice at its largest and a southern summer on Antarctica and the Australian
#: desert.
START_TIME = "2000-01-15"

#: Seed of every random field.
SEED = 20260101

#: Mean sea-level pressure [Pa].
P0 = 101325.0

#: Gravity, dry-air gas constant and Earth radius used to build fields [SI].
G = 9.80665
R_DRY = 287.04


@dataclasses.dataclass(frozen=True)
class World:
    """A model, its forcing and the state after the spin-up."""

    model: Any  # jcm.model.Model, run_backend="jax"
    forcing: Any  # jcm.forcing.ForcingData, time-dependent
    run_state: Any  # jcm.model.RunState: dynamics, physics carry, time, step


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class _Grid:
    """Longitudes, latitudes and hybrid-level coefficients of the model grid."""

    def __init__(self, coords) -> None:
        horizontal = coords.horizontal
        #: Degrees, ascending south to north and from the Greenwich meridian.
        self.lat = np.degrees(np.asarray(horizontal.latitudes, dtype=np.float64))
        self.lon = np.degrees(np.asarray(horizontal.longitudes, dtype=np.float64))
        self.nlon, self.nlat = horizontal.nodal_shape
        self.LON, self.LAT = np.meshgrid(self.lon, self.lat, indexing="ij")
        vertical = coords.vertical
        #: Mid-level hybrid coefficients, top level first: p = a + b ps.
        self.a = np.asarray(vertical.a_centers, dtype=np.float64)
        self.b = np.asarray(vertical.b_centers, dtype=np.float64)
        self.nlev = int(vertical.layers)

    def pressure(self, ps):
        """Mid-level pressure [Pa] for a surface pressure ``ps`` of shape (lon, lat)."""
        return self.a[:, None, None] + self.b[:, None, None] * ps

    def bump(self, lon0, lat0, wlon, wlat, power=2.0):
        """A smooth bump, 1 at the centre and 1/e at the half-widths."""
        dlon = (self.LON - lon0 + 180.0) % 360.0 - 180.0
        return np.exp(-(((dlon / wlon) ** 2 + ((self.LAT - lat0) / wlat) ** 2)
                        ** (power / 2.0)))

    def noise(self, rng, amplitude, kmax=4, lmax=3):
        """Smooth noise of standard deviation ``amplitude``, from few low modes."""
        out = np.zeros_like(self.LON)
        for m in range(1, kmax + 1):
            for n in range(1, lmax + 1):
                out += (rng.normal() / np.sqrt(m * n)
                        * np.cos(m * np.radians(self.LON) + rng.uniform(0, 2 * np.pi))
                        * np.cos(n * np.radians(self.LAT) + rng.uniform(0, 2 * np.pi)))
        return amplitude * out / out.std()


def _season(month: int) -> float:
    """-1 in mid-January, +1 in mid-July (month 0..11): the northern summer."""
    return float(-np.cos(2.0 * np.pi * (month + 0.5) / 12.0))


# ---------------------------------------------------------------------------
# Geography: land, mountains, deserts, vegetation, pollution
# ---------------------------------------------------------------------------

#: Continents as (lon0, lat0, half-width lon, half-width lat) [deg] of a smooth
#: ellipse: Eurasia, Europe, India, South-East Asia, Arabia, Africa, North and
#: Central America, South America, Australia, Greenland. Antarctica is a polar
#: cap (see :class:`_Geography`).
_CONTINENTS = (
    (80.0, 52.0, 70.0, 22.0), (15.0, 48.0, 25.0, 12.0), (78.0, 22.0, 12.0, 12.0),
    (105.0, 15.0, 12.0, 10.0), (47.0, 24.0, 12.0, 9.0), (20.0, 5.0, 28.0, 33.0),
    (260.0, 48.0, 35.0, 22.0), (270.0, 18.0, 15.0, 10.0), (300.0, -15.0, 18.0, 35.0),
    (134.0, -25.0, 22.0, 12.0), (320.0, 73.0, 18.0, 10.0),
)


class _Geography:
    """The made-up land surface every other field is built on."""

    def __init__(self, grid: _Grid, rng) -> None:
        g = self.grid = grid
        # Land fraction of a cell. The transition is about one cell wide, so
        # some coastal cells are fractional.
        land = np.zeros_like(g.LON)
        for lon0, lat0, wlon, wlat in _CONTINENTS:
            dlon = (g.LON - lon0 + 180.0) % 360.0 - 180.0
            distance = np.sqrt((dlon / wlon) ** 2 + ((g.LAT - lat0) / wlat) ** 2)
            land = np.maximum(land, _sigmoid(12.0 * (1.0 - distance)))
        antarctica = _sigmoid((-66.0 - g.LAT) / 2.0)
        self.land = np.clip(np.maximum(land, antarctica), 0.0, 1.0)
        # Glacier share of the land: the Antarctic and Greenland ice sheets.
        greenland = g.bump(320.0, 73.0, 14.0, 8.0, power=4.0)
        self.glacier = np.clip(np.maximum(antarctica, greenland), 0.0, 1.0) * (self.land > 0.3)

        # Mean orography [m]: low plateaus everywhere on land, the major ranges
        # at their real places and heights (T63 file maximum 5.3 km), ice sheets.
        ranges = (
            (88.0, 33.0, 18.0, 7.0, 4600.0),    # Tibet and the Himalaya
            (250.0, 45.0, 8.0, 15.0, 2300.0),   # Rocky Mountains
            (290.0, -18.0, 4.0, 25.0, 3400.0),  # Andes
            (10.0, 46.0, 4.0, 2.5, 1900.0),     # Alps
            (38.0, 8.0, 6.0, 6.0, 1800.0),      # Ethiopian highlands
            (140.0, -25.0, 10.0, 6.0, 300.0),   # Australian highlands
            (320.0, 73.0, 12.0, 8.0, 2400.0),   # Greenland
            (0.0, -85.0, 360.0, 12.0, 2400.0),  # Antarctic plateau
        )
        orog = 250.0 * self.land + g.noise(rng, 150.0) * self.land
        for lon0, lat0, wlon, wlat, height in ranges:
            orog = orog + height * g.bump(lon0, lat0, wlon, wlat)
        self.orog = np.where(self.land > 0.05, np.maximum(orog, 5.0), 0.0)

        # Sub-grid orography statistics of the Lott-Miller scheme. Ranges from
        # the T63 file (orostd to 1.8 km, orosig to 0.07, orogam 0..1, orothe
        # -90..90, oropic above and oroval below the mean); the world's
        # statistics are larger than the T63 file's slopes so that the scheme's
        # peak-minus-mean and standard-deviation gates are open over every range.
        rough = np.clip(self.orog / 3000.0, 0.0, 1.5)
        self.orostd = np.where(self.land > 0.05, 25.0 + 450.0 * rough
                               + np.abs(g.noise(rng, 40.0)), 0.0)
        self.orosig = np.where(self.land > 0.05, 0.01 + 0.05 * np.clip(rough, 0.0, 1.0)
                               + 0.005 * np.abs(g.noise(rng, 1.0)), 0.0)
        self.orogam = np.where(self.land > 0.05, np.clip(0.55 + 0.35 * g.noise(rng, 1.0),
                                                         0.0, 1.0), 0.0)
        self.orothe = np.where(self.land > 0.05, np.clip(60.0 * g.noise(rng, 1.0),
                                                         -90.0, 90.0), 0.0)
        self.oropic = np.where(self.land > 0.05, self.orog + 2.4 * self.orostd, 0.0)
        self.oroval = np.where(self.land > 0.05,
                               np.maximum(self.orog - 1.8 * self.orostd, 0.0), 0.0)

        # Deserts (Sahara, Arabia, Gobi, Taklamakan, Australian interior,
        # Kalahari, Atacama, Great Basin) and humid forest.
        deserts = ((15.0, 22.0, 30.0, 7.0, 1.0), (47.0, 24.0, 10.0, 6.0, 1.0),
                   (105.0, 42.0, 12.0, 5.0, 0.8), (82.0, 39.0, 6.0, 3.0, 0.8),
                   (134.0, -26.0, 15.0, 8.0, 0.9), (22.0, -24.0, 8.0, 5.0, 0.7),
                   (289.0, -23.0, 3.0, 6.0, 0.6), (245.0, 39.0, 7.0, 4.0, 0.5))
        self.desert = np.clip(sum(w * g.bump(lo, la, wl, wa, power=4.0)
                                  for lo, la, wl, wa, w in deserts), 0.0, 1.0) * (self.land > 0.3)
        forests = ((305.0, -3.0, 14.0, 10.0, 1.0), (22.0, 0.0, 9.0, 6.0, 1.0),
                   (110.0, 3.0, 12.0, 6.0, 0.9), (100.0, 60.0, 60.0, 8.0, 0.8),
                   (277.0, 35.0, 9.0, 7.0, 0.5), (15.0, 52.0, 12.0, 5.0, 0.4))
        self.forest = np.clip(sum(w * g.bump(lo, la, wl, wa, power=4.0)
                                  for lo, la, wl, wa, w in forests), 0.0, 1.0) \
            * (self.land > 0.3) * (1.0 - self.desert) * (1.0 - self.glacier)

        # Polluted regions: East China, India, Europe, the eastern United
        # States, with a shipping network over the oceans.
        centres = ((115.0, 33.0, 8.0, 6.0, 1.0), (80.0, 22.0, 7.0, 6.0, 0.7),
                   (10.0, 50.0, 10.0, 5.0, 0.7), (275.0, 38.0, 9.0, 5.0, 0.6),
                   (135.0, 36.0, 5.0, 4.0, 0.4), (30.0, 30.0, 6.0, 4.0, 0.3))
        self.industry = sum(w * g.bump(lo, la, wl, wa) for lo, la, wl, wa, w in centres) \
            * (self.land > 0.3)
        lanes = ((330.0, 38.0, 30.0, 6.0, 1.0), (180.0, 36.0, 40.0, 6.0, 0.7),
                 (80.0, 6.0, 25.0, 4.0, 1.0), (115.0, 15.0, 10.0, 8.0, 0.8),
                 (20.0, 35.0, 12.0, 3.0, 0.6))
        self.shipping = np.clip(sum(w * g.bump(lo, la, wl, wa) for lo, la, wl, wa, w in lanes),
                                0.0, 1.0) * (self.land < 0.2)
        self.rng_state = rng.bit_generator.state

    def burning(self, month: int):
        """Open-burning intensity (0..1): savannas burn in the local dry season."""
        g, sea = self.grid, _season(month)
        north = g.bump(15.0, 9.0, 25.0, 5.0) * max(-sea, 0.0)
        south = g.bump(25.0, -12.0, 15.0, 5.0) * max(sea, 0.0)
        amazon = g.bump(305.0, -10.0, 10.0, 5.0) * max(sea, 0.0)
        india_asia = g.bump(100.0, 17.0, 12.0, 6.0) * max(-sea, 0.0)
        return np.clip(north + south + amazon + india_asia, 0.0, 1.0) * (self.land > 0.3)


# ---------------------------------------------------------------------------
# Surface boundary conditions (the contents of ``forcing_pd.nc`` and the terrain file)
# ---------------------------------------------------------------------------

def _terrain_dataset(grid: _Grid, geo: _Geography) -> xr.Dataset:
    """Orography, land-sea mask and sub-grid statistics in the terrain-file layout."""
    dims = ("lon", "lat")
    return xr.Dataset(
        {"orog": (dims, geo.orog), "lsm": (dims, geo.land),
         "orostd": (dims, geo.orostd), "orosig": (dims, geo.orosig),
         "orogam": (dims, geo.orogam), "orothe": (dims, geo.orothe),
         "oropic": (dims, geo.oropic), "oroval": (dims, geo.oroval)},
        coords={"lon": grid.lon, "lat": grid.lat})


def _month_times() -> np.ndarray:
    """Month labels of a twelve-record climatology (only the month is read)."""
    return np.array([np.datetime64(f"2000-{m:02d}-16") for m in range(1, 13)],
                    dtype="datetime64[ns]")


def _surface_dataset(grid: _Grid, geo: _Geography, rng) -> xr.Dataset:
    """The surface climatology in the layout of the bundles' ``forcing_pd.nc``.

    Ranges of the T63 file: ``sst`` 271-307 K, ``stl`` 212-316 K, ``alb``
    0.05-0.85, ``snowc`` 0-1 (SWE/sd2sc, clipped), ``soilw_am``/``soilw_rel``
    0-1.
    """
    g = grid
    sst_noise = g.noise(rng, 0.6)
    stl_noise = g.noise(rng, 2.0)
    wet_noise = g.noise(rng, 0.08)
    names = ("sst", "icec", "stl", "soilw_am", "soilw_rel", "snowc")
    series = {k: [] for k in names}
    for month in range(12):
        sea = _season(month)
        # Thermal equator 6 degrees from the equator towards the summer hemisphere.
        phi = np.radians(g.LAT - 6.0 * sea)
        raw = 300.5 - 34.5 * np.sin(phi) ** 2 + sst_noise
        raw += 1.5 * g.bump(150.0, 5.0, 25.0, 10.0)       # western Pacific warm pool
        raw -= 2.0 * g.bump(260.0, 0.0, 30.0, 5.0)        # eastern Pacific cold tongue
        # Open water never cools below the freezing point of sea water; sea ice
        # forms where the unconstrained temperature is below it.
        sst = np.clip(raw, 271.4, 307.0)
        icec = np.clip((272.6 - raw) / 2.0, 0.0, 1.0) * (geo.land < 0.5)

        # Land skin temperature: a latitudinal profile, a seasonal cycle that
        # grows with latitude, the lapse rate with height, hot deserts.
        stl = (303.0 - 55.0 * np.sin(np.radians(g.LAT)) ** 2
               + 14.0 * sea * np.sin(np.radians(g.LAT))
               - 6.5e-3 * geo.orog + 6.0 * geo.desert * max(sea, 0.3) + stl_noise)
        stl = np.where(geo.land > 0.5, np.clip(stl, 215.0, 318.0),
                       np.clip(sst, 271.4, 307.0))
        # Snow cover (SWE/sd2sc, capped at 1): where the land is below freezing,
        # and on the high mountains in every month.
        snow = np.clip((273.5 - stl) / 6.0, 0.0, 1.0) * (geo.land > 0.5)
        snow = np.maximum(snow, np.clip((geo.orog - 3200.0) / 800.0, 0.0, 1.0))
        snow = np.clip(snow, 0.0, 1.0) * (geo.land > 0.5) * (1.0 - geo.glacier)
        # Soil wetness (ws/wsmx): dry deserts, wet forests, a wetter summer
        # hemisphere in the mid-latitudes.
        wet = 0.55 + 0.3 * geo.forest - 0.5 * geo.desert + wet_noise \
            + 0.05 * sea * np.sign(g.LAT)
        wet = np.clip(wet, 0.02, 1.0) * (geo.land > 0.5) * (1.0 - geo.glacier)
        series["sst"].append(sst)
        series["icec"].append(icec)
        series["stl"].append(stl)
        series["snowc"].append(snow)
        series["soilw_rel"].append(wet)
        series["soilw_am"].append(np.clip(0.8 * wet, 0.0, 1.0))
    # Background land albedo of the snow-free, non-glacier land.
    alb = np.where(geo.land > 0.5, 0.17 + 0.18 * geo.desert - 0.06 * geo.forest, 0.07)
    alb = np.where(geo.glacier > 0.5, 0.80, alb)
    dims3 = ("lon", "lat", "time")
    data = {k: (dims3, np.stack(v, axis=-1)) for k, v in series.items()}
    data["alb"] = (("lon", "lat"), alb)
    data["forest"] = (("lon", "lat"), geo.forest)
    data["glac"] = (("lon", "lat"), geo.glacier)
    return xr.Dataset(data, coords={"lon": g.lon, "lat": g.lat, "time": _month_times()})


# ---------------------------------------------------------------------------
# Ozone, oxidants, emissions, DMS, dust, volcanoes, SLIM properties
# ---------------------------------------------------------------------------

def _tropopause_pressure(grid: _Grid) -> np.ndarray:
    """Tropopause pressure [Pa]: 100 hPa in the tropics, 300 hPa at the poles."""
    return 10000.0 + 20000.0 * np.sin(np.radians(grid.LAT)) ** 2


def _ozone_vmr(grid: _Grid, geo: _Geography, month: int) -> np.ndarray:
    """Ozone mole fraction (nlev, lon, lat): a stratospheric layer, a tropospheric floor.

    Targets the bundles' ``ozone_pd.nc``: 9.7e-6 at 10 hPa in the tropics, 2-4e-8
    in the lower troposphere, 1-3e-7 near the tropopause, and a summertime
    maximum over the polluted northern continents.
    """
    sea = _season(month)
    p = grid.pressure(np.full(grid.LON.shape, P0))
    sin2 = np.sin(np.radians(grid.LAT)) ** 2
    ln_ratio = np.log(p / _tropopause_pressure(grid))
    in_troposphere = _sigmoid(10.0 * ln_ratio)
    peak = 1000.0 * (1.0 + 3.0 * sin2)
    stratosphere = ((9.7e-6 - 4.0e-6 * sin2) * np.exp(-0.5 * (np.log(p / peak) / 1.1) ** 2)
                    * (1.0 + 0.12 * sea * np.sign(grid.LAT) * -1.0) + 2.0e-7)
    troposphere = (2.5e-8 + 1.0e-7 * np.clip(1.0 - p / 30000.0, 0.0, 1.0)
                   + 3.0e-8 * geo.industry * max(sea, 0.0))
    return in_troposphere * troposphere + (1.0 - in_troposphere) * stratosphere


def _ozone_climatology(grid: _Grid, geo: _Geography):
    """``OzoneClimatology`` as ``OzoneClimatology.from_file`` builds it, in ppmv."""
    from jcm.forcing import WRAP_YEAR, make_time_series
    from jcm.ozone_climatology import OzoneClimatology

    o3 = np.stack([_ozone_vmr(grid, geo, m) for m in range(12)]) * 1.0e6
    columns = o3.reshape(12, grid.nlev, grid.nlon * grid.nlat)
    months = np.arange("2001-01", "2002-01", dtype="datetime64[M]").astype("datetime64[s]")
    series = make_time_series(jnp.asarray(columns, dtype=jnp.float32), months,
                              align_mode=WRAP_YEAR, anchors="mid_month")
    return OzoneClimatology(o3_ppmv=series)


def _oxidant_dataset(grid: _Grid, geo: _Geography) -> xr.Dataset:
    """Monthly oxidant mole fractions in the layout of ``oxidants_pd.nc``.

    ``(time, mlev, lat, lon)``, levels top first. Ranges from that file: OH
    3e-14 .. 1.5e-13 in the troposphere (daily mean) and up to 4e-10 in the
    stratosphere; NO3 1e-13 .. 1.5e-11 (largest in polluted surface air);
    H2O2 2e-10 .. 1e-9 at the surface and larger in the mid troposphere.
    """
    p = grid.pressure(np.full(grid.LON.shape, P0))
    in_troposphere = _sigmoid(10.0 * np.log(p / _tropopause_pressure(grid)))
    weight = p / P0
    out = {"OH_VMR_avrg": [], "NO3_VMR_avrg": [], "O3_VMR_avrg": [], "H2O2_VMR_avrg": []}
    for month in range(12):
        sea = _season(month)
        sunny = np.cos(np.radians(grid.LAT - 10.0 * sea)) ** 2
        oh = in_troposphere * (3.0e-14 + 1.2e-13 * sunny * (0.3 + 0.7 * weight)) \
            + (1.0 - in_troposphere) * (4.0e-10 * np.exp(-0.5 * (np.log(p / 500.0) / 1.8) ** 2)
                                        + 1.0e-13)
        no3 = in_troposphere * (1.0e-13 + 1.2e-11 * geo.industry * weight ** 3
                                + 5.0e-13 * weight ** 2) \
            + (1.0 - in_troposphere) * 2.0e-11 * np.exp(-0.5 * (np.log(p / 2000.0) / 1.5) ** 2)
        h2o2 = in_troposphere * (2.0e-10 + 8.0e-10 * np.cos(np.radians(grid.LAT)) ** 2
                                 * weight ** 1.5) + (1.0 - in_troposphere) * 3.0e-11
        out["OH_VMR_avrg"].append(oh)
        out["NO3_VMR_avrg"].append(no3)
        out["O3_VMR_avrg"].append(_ozone_vmr(grid, geo, month))
        out["H2O2_VMR_avrg"].append(h2o2)
    dims = ("time", "mlev", "lat", "lon")
    data = {name: (dims, np.stack(values).swapaxes(-1, -2).astype(np.float32))
            for name, values in out.items()}
    return xr.Dataset(data, coords={"time": _month_times(), "lat": grid.lat,
                                    "lon": grid.lon})


#: Peak surface fluxes [kg m-2 s-1] of each emission channel at the world's hot
#: spots, below the T63 file's maxima (so2 2e-10 surface, 4e-9 elevated, 7e-11
#: shipping, 1e-10 burning; bc 4e-11, 4e-11, 7e-13, 5e-11; oc 1e-10, 4e-11,
#: 5e-13, 1.5e-9) because a T21 cell averages nine T63 cells.
_EMISSION_PEAK = {
    "surface_combustion": {"so2": 1.0e-10, "bc": 2.0e-11, "oc": 5.0e-11},
    "elevated_industrial": {"so2": 1.5e-9, "bc": 1.5e-11, "oc": 1.5e-11},
    "shipping": {"so2": 3.0e-11, "bc": 3.0e-13, "oc": 2.0e-13},
    "biomass_burning": {"so2": 5.0e-11, "bc": 2.5e-11, "oc": 5.0e-10},
}
#: Residential-heating and energy-sector shares of their parent super-sectors,
#: which HAM sizes differently; the channels are subsets of the parents.
_EMISSION_SUBSET = {"residential": ("surface_combustion", 0.4),
                    "energy": ("elevated_industrial", 0.7)}


def _emission_dataset(grid: _Grid, geo: _Geography) -> xr.Dataset:
    """Monthly prescribed emissions: ``emis_<sector>_<species>`` of the mirror's bundles."""
    pattern = {
        "surface_combustion": lambda m: geo.industry + 0.03 * geo.land,
        "elevated_industrial": lambda m: geo.industry ** 1.5,
        "shipping": lambda m: geo.shipping,
        "biomass_burning": geo.burning,
    }
    fields: dict[str, list] = {}
    for sector, species in _EMISSION_PEAK.items():
        for name, peak in species.items():
            fields[f"emis_{sector}_{name}"] = [
                peak * pattern[sector](m) for m in range(12)]
    for subset, (parent, share) in _EMISSION_SUBSET.items():
        for name in ("so2", "bc", "oc"):
            # Heating emissions peak in the cold season.
            cold = [1.0 - 0.5 * _season(m) if subset == "residential" else 1.0
                    for m in range(12)]
            fields[f"emis_{subset}_{name}"] = [
                share * c * f for c, f in zip(cold, fields[f"emis_{parent}_{name}"])]
    # Biogenic organic carbon (SOA precursor): forests, strongest in summer.
    fields["emis_biogenic_oc"] = [
        8.0e-11 * geo.forest * (0.5 + 0.5 * max(_season(m), 0.0)) for m in range(12)]
    dims = ("time", "lon", "lat")
    data = {k: (dims, np.stack(v)) for k, v in fields.items()}
    for key in data:
        data[key][1].setflags(write=False)
    ds = xr.Dataset({k: (dims, np.stack(v)) for k, v in fields.items()},
                    coords={"time": _month_times(), "lon": grid.lon, "lat": grid.lat})
    for key in ds.data_vars:
        ds[key].attrs["units"] = "kg m-2 s-1"
    return ds


def _dms_dataset(grid: _Grid, geo: _Geography) -> xr.Dataset:
    """Seawater DMS [nmol/L] as the Lana et al. (2011) file: ``(time, lat, lon)``.

    The T63 file ranges 1e-15 .. 46 with mean 2.3: small in the oligotrophic
    subtropical gyres, large at high latitudes in the local summer.
    """
    ocean = 1.0 - np.clip(geo.land, 0.0, 1.0)
    fields = []
    for month in range(12):
        sea = _season(month)
        high_latitude = np.abs(np.sin(np.radians(grid.LAT))) ** 2
        summer = 0.5 * (1.0 + sea * np.sign(grid.LAT))
        dms = ocean * (1.5 + 14.0 * high_latitude * summer
                       + 4.0 * grid.bump(240.0, 0.0, 40.0, 6.0))
        fields.append(dms.T)  # (lat, lon)
    ds = xr.Dataset({"DMS_sea": (("time", "lat", "lon"), np.stack(fields))},
                    coords={"time": _month_times(), "lat": grid.lat, "lon": grid.lon})
    ds["DMS_sea"].attrs["units"] = "nanomol l-1"
    return ds


#: Boxes (lon from, lon to, lat from, lat to) of the dust-region tuning index of
#: ``dust_regions.nc`` (Huneeus et al. 2011): 1 elsewhere, 2 North America, 3
#: South America, 4 North Africa, 5 South Africa, 6 the Middle East, 7 Asia, 8
#: Australia. Later boxes win where they overlap.
_DUST_REGION_BOXES = (
    (2, 230.0, 300.0, 20.0, 60.0), (3, 280.0, 330.0, -55.0, 10.0),
    (5, 10.0, 50.0, -35.0, -5.0), (7, 60.0, 140.0, 25.0, 55.0),
    (8, 110.0, 155.0, -40.0, -10.0), (6, 35.0, 60.0, 15.0, 35.0),
    (4, 340.0, 360.0, 10.0, 35.0), (4, 0.0, 40.0, 10.0, 35.0),
)


def _dust_datasets(grid: _Grid, geo: _Geography, rng) -> dict[str, xr.Dataset]:
    """The five HAMMOZ dust inputs plus the MSG map, each in its file's layout."""
    coords = {"lat": grid.lat, "lon": grid.lon}
    dims = ("lat", "lon")
    land = geo.land > 0.3

    def to_file(a):
        return np.asarray(a).T  # (lon, lat) -> (lat, lon)

    potential = []
    wobble = grid.noise(rng, 0.1)
    for month in range(12):
        seasonal = 0.85 + 0.15 * np.cos(2.0 * np.pi * (month - 5) / 12.0)
        potential.append(to_file(np.clip(geo.desert * seasonal + wobble * geo.desert,
                                         0.0, 1.0) * land))
    pot = xr.Dataset({"pot_source": (("time", "lat", "lon"), np.stack(potential))},
                     coords={"time": _month_times(), **coords})

    paleolakes = (grid.bump(17.0, 16.0, 4.0, 3.0) + 0.6 * grid.bump(138.0, -28.0, 3.0, 2.0)
                  + 0.5 * grid.bump(300.0, -20.0, 3.0, 3.0))
    preferential = xr.Dataset({"source": (dims, to_file(np.clip(paleolakes, 0.0, 1.0) * land))},
                              coords=coords)

    # Tegen's global textures (a partition with a residual type 1) and Cheng's
    # East-Asian textures, which overlap the first group over the Gobi.
    arid = land * (0.2 + 0.8 * geo.desert)
    weights = {"type2": 0.35, "type3": 0.25, "type4": 0.15, "type6": 0.10}
    soil = {name: (dims, to_file(w * arid)) for name, w in weights.items()}
    gobi = grid.bump(105.0, 42.0, 12.0, 5.0) * land
    for name, w in (("type13", 0.30), ("type14", 0.20), ("type15", 0.10),
                    ("type16", 0.15), ("type17", 0.10)):
        soil[name] = (dims, to_file(w * gobi))
    soil_types = xr.Dataset(soil, coords=coords)

    regions = np.ones(grid.LON.shape)
    for index, lon0, lon1, lat0, lat1 in _DUST_REGION_BOXES:
        regions = np.where((grid.LON >= lon0) & (grid.LON <= lon1)
                           & (grid.LAT >= lat0) & (grid.LAT <= lat1), float(index), regions)
    region_ds = xr.Dataset({"regions": (dims, to_file(regions))}, coords=coords)

    # MSG-SEVIRI dust-source activation frequency: observed maximum 0.39.
    msg = 0.39 * grid.bump(17.0, 16.0, 6.0, 4.0) + 0.25 * grid.bump(5.0, 24.0, 15.0, 5.0)
    msg = np.where(msg > 0.01, msg, 0.0)
    return {"dust_file": pot, "dust_preferential_file": preferential,
            "dust_soil_types_file": soil_types, "dust_regions_file": region_ds,
            "dust_msg_file": xr.Dataset({"dsaf": (dims, to_file(msg))}, coords=coords)}


def _volcanic_dataset(rng) -> xr.Dataset:
    """Volcanic SO2 in the layout of the mirror's ``volcanic_so2_cmip.nc``.

    Seven degassing volcanoes (20-100 kg/s of SO2 in total over the 500 m layers
    between two thirds of the vent altitude and the vent, as the CESM
    ``contvolcano`` file spreads them) and two eruptions on the day the spin-up
    starts: a 0.5 Tg injection at 14 km and a small one at 6 km.
    """
    vents = ((15.0, 37.7, 3300.0, 25.0), (-155.3, 19.4, 1200.0, 60.0),
             (-86.2, 12.0, 600.0, 30.0), (168.1, -16.3, 1200.0, 45.0),
             (29.2, -1.5, 3400.0, 35.0), (-67.0, -23.4, 5000.0, 20.0),
             (145.0, 14.0, 900.0, 15.0))
    interface = np.arange(0.0, 5501.0, 500.0)
    rate = np.zeros((len(vents), interface.size - 1))
    for i, (_, _, altitude, kg_per_s) in enumerate(vents):
        layers = (interface[:-1] + 250.0 >= 2.0 / 3.0 * altitude) \
            & (interface[:-1] < altitude)
        layers[:1] |= not layers.any()
        rate[i, layers] = kg_per_s / layers.sum()
    day = np.datetime64("2000-01-15")
    return xr.Dataset({
        "degassing_lat": ("source", np.array([v[1] for v in vents])),
        "degassing_lon": ("source", np.array([v[0] % 360.0 for v in vents])),
        "degassing_so2": (("source", "layer"), rate),
        "degassing_altitude_interface": ("interface", interface),
        "eruption_time": ("eruption", np.array([day, day, day - 40], dtype="datetime64[ns]")),
        "eruption_lat": ("eruption", np.array([14.1, -8.0, 46.0])),
        "eruption_lon": ("eruption", np.array([120.4, 112.0, 10.0])),
        "eruption_height": ("eruption", np.array([14000.0, 6000.0, 9000.0])),
        "eruption_depth": ("eruption", np.array([3000.0, 2000.0, 2000.0])),
        "eruption_so2": ("eruption", np.array([5.0e8, 2.0e7, 1.0e8])),
    })


def _slim_dataset(grid: _Grid, geo: _Geography, rng) -> xr.Dataset:
    """SLIM's surface dataset in the layout of the bundles' ``slim.nc``.

    Values follow SLIM's own ``mml_surdat`` (and the uniform values jcm's SLIM
    tests use): bucket capacity 150 kg/m2, evaporative resistance 150-1500 s/m
    (land mean 565), vegetation height 0.01-20 m, snow-free albedos 0.1-0.4 in
    the visible and 0.2-0.5 in the near infrared, snow albedos 0.95 / 0.65.
    """
    def monthly(function):
        fields = [function(_season(m)).T for m in range(12)]  # (lat, lon)
        return (("time", "lat", "lon"), np.stack(fields))

    desert, forest, glacier = geo.desert, geo.forest, geo.glacier
    grass = np.clip(1.0 - desert - forest - glacier, 0.0, 1.0)
    data = {
        "alb_gvd": monthly(lambda s: 0.09 + 0.16 * desert - 0.03 * forest + 0.01 * s),
        "alb_gvf": monthly(lambda s: 0.10 + 0.16 * desert - 0.03 * forest + 0.01 * s),
        "alb_gnd": monthly(lambda s: 0.22 + 0.20 * desert + 0.05 * forest),
        "alb_gnf": monthly(lambda s: 0.23 + 0.20 * desert + 0.05 * forest),
        "alb_svd": monthly(lambda s: 0.95 + 0 * desert),
        "alb_svf": monthly(lambda s: 0.95 + 0 * desert),
        "alb_snd": monthly(lambda s: 0.65 + 0 * desert),
        "alb_snf": monthly(lambda s: 0.65 + 0 * desert),
        "bucketdepth": monthly(lambda s: 150.0 + 250.0 * forest - 90.0 * desert
                               + 20.0 * s * grass),
        "snowmask": monthly(lambda s: 40.0 + 120.0 * forest + 0 * s),
        "evap_res": monthly(lambda s: 400.0 + 1100.0 * desert - 300.0 * forest
                            + 80.0 * s * grass),
        "roughness": monthly(lambda s: 0.01 + 0.6 * grass + 20.0 * forest + 0 * s),
        "soil_tk_1d": monthly(lambda s: 1.6 - 0.9 * desert + 0.4 * forest + 0 * s),
        "soil_cv_1d": monthly(lambda s: 2.0e6 - 6.0e5 * desert + 3.0e5 * forest + 0 * s),
        "glc_tk_1d": monthly(lambda s: 2.29 + 0 * desert),
        "glc_cv_1d": monthly(lambda s: 2.1e6 + 0 * desert),
        "glc_mask": (("lat", "lon"), (glacier.T > 0.5).astype(np.float32)),
    }
    return xr.Dataset(data, coords={"time": _month_times(), "lat": grid.lat,
                                    "lon": grid.lon})


# ---------------------------------------------------------------------------
# Nucleation inputs (HAM's PARNUC and O'Brien GCR tables)
# ---------------------------------------------------------------------------

#: Cutoff rigidities [GV] of the 15 blocks of the O'Brien tables.
_GCR_RIGIDITY = (0.0, 1.49533, 1.645602, 2.290738, 3.132255, 3.409885, 6.481128,
                 9.863007, 11.553481, 12.295567, 13.092122, 14.228849, 14.428264,
                 14.766466, 14.9)


def _write_nucleation_inputs(directory: Path) -> None:
    """Write stand-ins for the two HAMMOZ tables ``nucleation_scheme=2`` reads.

    The PARNUC table (Kazil and Lovejoy 2007) holds ln of the particle formation
    rate [cm-3 s-1] on the axes (temperature 180-320 K, relative humidity 1-101 %,
    H2SO4 1e5-5e9 cm-3, ion-pair rate 1-55 cm-3 s-1, condensation sink 0-0.1 s-1)
    of the real one, but on a coarser grid. The stand-in rises as H2SO4 to the
    fifth power, falls with temperature and the condensation sink, and rises
    with humidity and ionisation, which are the dependences of the real table;
    it is clipped to the real table's range of -247 .. 21. The GCR tables hold
    the O'Brien ion-pair production rate against column mass density (10-1100
    g cm-2) for 15 cutoff rigidities, with the shape of a Pfotzer maximum.
    """
    from scipy.io import netcdf_file

    axes = {
        "temperature": np.linspace(180.0, 320.0, 15),
        "RH": np.linspace(1.0, 101.0, 11),
        "H2SO4": np.geomspace(1.0e5, 5.0e9, 14),
        "ionization": np.geomspace(1.0, 55.0, 7),
        "condensation_sink": np.concatenate([[0.0], np.geomspace(2.0e-5, 0.1, 9)]),
    }
    t, rh, h, ion, cs = np.meshgrid(*axes.values(), indexing="ij")
    log_rate = (-6.0 + 5.0 * np.log(h / 1.0e7) - 0.12 * (t - 250.0) + 0.03 * (rh - 50.0)
                + 0.5 * np.log(ion / 3.0) - 20.0 * cs)
    log_rate = np.clip(log_rate, -247.0, 21.0)
    with netcdf_file(directory / "parnuc.15H2SO4.nc", "w") as nc:
        for name, values in axes.items():
            nc.createDimension(name, values.size)
            nc.createVariable(name, "d", (name,))[:] = values
        nc.createVariable("pfr", "f", tuple(axes))[:] = log_rate.astype(np.float32)

    column = np.arange(10.0, 1101.0, 10.0)
    for name, activity in (("gcr_ipr_solmin.txt", 1.0), ("gcr_ipr_solmax.txt", 0.75)):
        lines = ["Ion pair production rate (cm-3 s-1) versus column mass density (g cm-2)"]
        for rigidity in _GCR_RIGIDITY:
            peak = 40.0 + 8.0 * rigidity
            rate = (activity * 500.0 * np.exp(-rigidity / 7.0)
                    * (column / peak) * np.exp(1.0 - column / peak)
                    + 2.5 * np.exp(-(column - 1000.0) / 900.0))
            lines += ["", f"{rigidity:.6f}D0 GV vertical cutoff rigidity", "",
                      " g cm-2      cm-3 s-1"]
            lines += [f"{c:9.3f} {r:.3f}" for c, r in zip(column, rate)]
        (directory / name).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Model and forcing
# ---------------------------------------------------------------------------

#: Nucleation scheme of the world: the preset's own (Kazil and Lovejoy 2007).
NUCLEATION_SCHEME = 2


def _compose(overrides: list[str]):
    """Compose jcm's run configuration with ``overrides``, as its command line does."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.core.singleton import Singleton

    from jcm.configurations import CONFIG_DIR

    saved = Singleton.get_state()
    try:
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
            return compose(config_name="config",
                           overrides=overrides)
    finally:
        Singleton.set_state(saved)


def _config_overrides() -> list[str]:
    return [
        f"+configuration={CONFIGURATION}",
        f"grid.spectral_truncation={TRUNCATION}",
        # The packaged recipe lets the physics choose; its terms ask for
        # semi-Lagrangian transport, which is named here so the world cannot
        # drift to the Eulerian core.
        "dycore.advection=semi_lagrangian",
        f"physics.jam_microphysics_options.nucleation_scheme={NUCLEATION_SCHEME}",
        f"run.start_time={START_TIME}",
        "run.backend=jax",
    ]


@contextlib.contextmanager
def _environment(**variables):
    """Set environment variables for the duration of the block."""
    saved = {k: os.environ.get(k) for k in variables}
    os.environ.update(variables)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _build_model(workdir: Path):
    """Build the model with jcm's builders; return ``(model, grid, geography, rng)``.

    The terrain is a file in the layout of the packaged ``terrain.nc`` and goes
    through the ``terrain=from_file`` builder; the nucleation tables are files
    in ``$HAM_INPUT_DIR``.
    """
    from jcm import runners

    overrides = _config_overrides()
    coords = runners.build_coords(_compose(overrides))
    grid = _Grid(coords)
    rng = np.random.default_rng(SEED)
    geo = _Geography(grid, rng)
    terrain_file = workdir / "terrain.nc"
    _terrain_dataset(grid, geo).to_netcdf(terrain_file)
    nucleation = workdir / "ham_input"
    nucleation.mkdir()
    _write_nucleation_inputs(nucleation)
    cfg = _compose(overrides + ["terrain=from_file", f"terrain.file='{terrain_file}'",
                                "terrain.interpolate=false"])
    runners.apply_constants_overrides(cfg)
    with _environment(HAM_INPUT_DIR=str(nucleation)), warnings.catch_warnings():
        # T21 is outside the resolution-dependent defaults' tabulated range
        # (T31-T255); jcm holds the T31 row and warns.
        warnings.filterwarnings("ignore", message=".*outside the tabulated range.*")
        model = runners.build_model(cfg)
    return model, grid, geo, rng


def _build_forcing(model, grid: _Grid, geo: _Geography, rng):
    """The run's :class:`~jcm.forcing.ForcingData`, every input through its reader."""
    from jcm import constants as c
    from jcm import forcing as fc

    coords = model.coords
    lat, lon = grid.lat, grid.lon
    forcing = fc.ForcingData.from_dataset(
        _surface_dataset(grid, geo, rng), coords=coords, align_mode="wrap_year",
        monthly_anchors="mid_month")

    from jcm.physics.surface.slim.properties import read_slim_properties
    slim = read_slim_properties(_slim_dataset(grid, geo, rng), lat, lon,
                                source="synthetic SLIM dataset")

    emissions = fc.read_anthropogenic_emissions(_emission_dataset(grid, geo),
                                                align_mode="wrap_year")
    fc.validate_emissions_grid(emissions, coords, "synthetic emissions")

    dust = _dust_datasets(grid, geo, rng)
    dust_fields = {
        "dust_source": fc.read_dust_source(dust["dust_file"], lat, lon),
        "dust_preferential": fc.read_dust_preferential(
            dust["dust_preferential_file"], lat, lon),
        "dust_soil_types": fc.read_dust_soil_types(dust["dust_soil_types_file"], lat, lon),
        "dust_regions": fc.read_dust_regions(dust["dust_regions_file"], lat, lon),
        "dust_msg": fc.read_dust_msg_source(dust["dust_msg_file"], lat, lon),
    }

    locate, area = fc.gaussian_grid_columns(
        lat, lon, np.asarray(coords.horizontal.quadrature_weights), c.rearth)
    volcanic = fc.read_volcanic_emissions(_volcanic_dataset(rng), locate, area)

    oxidants = fc.read_oxidant_vmr(_oxidant_dataset(grid, geo), grid.nlev, lat, lon,
                                   align_mode="wrap_year", anchors="mid_month")
    return forcing.copy(
        ozone_climatology=_ozone_climatology(grid, geo),
        slim_properties=slim,
        anthropogenic_emissions=emissions,
        dms_seawater=fc.read_dms_seawater(_dms_dataset(grid, geo), lat, lon),
        volcanic_emissions=volcanic,
        oxidant_vmr=oxidants,
        **dust_fields)


# ---------------------------------------------------------------------------
# Initial state
# ---------------------------------------------------------------------------

#: US Standard Atmosphere 1976 (pressure [Pa], temperature [K]); the base
#: profile of the initial temperature, interpolated linearly in ln p.
_STANDARD_ATMOSPHERE = (
    (101325.0, 288.15), (89876.0, 281.65), (54020.0, 255.65), (26500.0, 223.25),
    (22632.0, 216.65), (5475.0, 216.65), (868.0, 228.65), (110.9, 270.65),
    (66.9, 270.65), (3.96, 214.65), (0.37, 186.87),
)


def _standard_temperature(p) -> np.ndarray:
    anchors = np.array(_STANDARD_ATMOSPHERE)[::-1]
    return np.interp(np.log(p), np.log(anchors[:, 0]), anchors[:, 1])


def _saturation_humidity(temperature, p) -> np.ndarray:
    """Saturation specific humidity over water [kg/kg] (Bolton 1980, as jcm's)."""
    from jcm.physics.diagnostics.moist_air_state import bolton_saturation_vapor_pressure
    es = np.asarray(bolton_saturation_vapor_pressure(jnp.asarray(temperature)))
    return 0.622 * es / np.maximum(p - es, 1.0)


@dataclasses.dataclass
class _Atmosphere:
    """The fields of the initial state, all (nlev, lon, lat), top level first."""

    p: np.ndarray
    ps: np.ndarray
    u: np.ndarray
    v: np.ndarray
    temperature: np.ndarray
    q: np.ndarray
    tracers: dict


def _atmosphere(grid: _Grid, geo: _Geography, rng) -> _Atmosphere:
    """Temperature, wind, humidity, cloud and aerosol of the initial state."""
    g = grid
    lat, lon = np.radians(g.LAT), np.radians(g.LON)
    sea = _season(0)  # January

    # --- surface pressure: hydrostatic over the orography, plus highs at 30
    # degrees and lows at the equator and 60 degrees, and planetary waves.
    surface = P0 * np.exp(-G * geo.orog / (R_DRY * 275.0))
    surface = surface * (1.0 + (900.0 * -np.cos(6.0 * lat)
                                + 500.0 * np.cos(2.0 * lon + 0.7) * np.sin(2.0 * lat) ** 2
                                ) / P0)
    ps = surface
    p = g.pressure(ps)
    sigma = p / ps

    # --- temperature: standard atmosphere, a warm tropical and cold polar
    # troposphere, a cold tropical tropopause, and a warm anomaly in the lowest
    # kilometre over the warm pool and the equatorial forests (conditionally
    # unstable columns for deep convection).
    phi_eff = lat - np.radians(6.0 * sea)
    troposphere = np.clip((p - 15000.0) / np.maximum(ps - 15000.0, 1.0), 0.0, 1.0) ** 0.8
    temperature = _standard_temperature(p) + troposphere * (12.0 - 34.0 * np.sin(phi_eff) ** 2)
    temperature -= 18.0 * np.cos(lat) ** 2 * np.exp(-0.5 * (np.log(p / 10000.0) / 0.35) ** 2)
    convective = np.clip(g.bump(150.0, 5.0, 25.0, 10.0) + g.bump(305.0, -5.0, 14.0, 9.0)
                         + g.bump(22.0, -2.0, 9.0, 6.0) + g.bump(115.0, -3.0, 10.0, 6.0),
                         0.0, 1.0)
    low = np.clip((sigma - 0.85) / 0.15, 0.0, 1.0)
    temperature += 1.5 * convective * low
    temperature += g.noise(rng, 0.5) * troposphere
    # Cold-air outbreaks off the east coasts of Asia and North America: air at
    # 265-270 K in the lowest 2-3 km over water at 280-286 K. The surface
    # fluxes make these columns convect, shallowly.
    outbreak = np.clip(g.bump(145.0, 40.0, 24.0, 12.0) + g.bump(308.0, 50.0, 26.0, 13.0),
                       0.0, 1.0)
    temperature -= 26.0 * outbreak * np.clip((sigma - 0.5) / 0.5, 0.0, 1.0) ** 0.5

    # --- wind: subtropical westerly jets (stronger in the winter hemisphere),
    # trade easterlies, planetary waves, and the low-level trade convergence.
    jet = (36.0 * np.exp(-(((g.LAT - 36.0) / 13.0) ** 2))
           + 28.0 * np.exp(-(((g.LAT + 42.0) / 13.0) ** 2)))
    aloft = np.exp(-0.5 * (np.log(p / 25000.0) / 0.9) ** 2)
    trades = -7.0 * np.exp(-((g.LAT / 18.0) ** 2)) * np.clip(sigma, 0.0, 1.0) ** 2
    stratosphere = (25.0 * np.tanh(g.LAT / 30.0) * np.exp(-0.5 * (np.log(p / 1000.0) / 1.5) ** 2))
    u = jet * aloft + trades + stratosphere
    waves = np.cos(3.0 * lon + 1.0) + 0.6 * np.cos(5.0 * lon + 0.3)
    v = (6.0 * waves * (np.exp(-(((g.LAT - 45.0) / 15.0) ** 2))
                        + np.exp(-(((g.LAT + 45.0) / 15.0) ** 2))) * aloft
         - 2.5 * np.sin(2.0 * lat) * np.exp(-((g.LAT / 25.0) ** 2))
         * np.clip(sigma - 0.5, 0.0, 1.0) * 2.0)
    u = u + g.noise(rng, 1.0) * aloft
    v = v + g.noise(rng, 1.0) * aloft
    # Surface drag: winds go to zero at the (orographic) surface.
    inflow = np.clip(g.bump(160.0, 33.0, 16.0, 7.0) + g.bump(320.0, 38.0, 16.0, 7.0)
                     + g.bump(100.0, 28.0, 14.0, 6.0), 0.0, 1.0)
    u = u + 8.0 * inflow * np.clip(sigma - 0.5, 0.0, 1.0) * np.sin(3.0 * lon)
    v = v + 10.0 * inflow * np.clip(sigma - 0.5, 0.0, 1.0)
    drag = 1.0 - 0.7 * np.clip((sigma - 0.9) / 0.1, 0.0, 1.0)
    u, v = u * drag, v * drag
    # Strong surface winds over the dust sources (harmattan, shamal, Gobi and
    # Australian westerlies): 10 m winds of 6-12 m/s after the spin-up, above the saltation
    # threshold and, in places, above the 10 m/s switch of the dust scheme's
    # soil texture. Weighted to the lowest 4 km: a shallower layer is spun down
    # by surface friction within the spin-up.
    low = np.clip((sigma - 0.55) / 0.45, 0.0, 1.0) ** 0.5
    for lon0, lat0, wlon, wlat, du, dv in (
            (5.0, 22.0, 40.0, 12.0, -24.0, -15.0), (50.0, 27.0, 18.0, 10.0, -20.0, -20.0),
            (105.0, 42.0, 24.0, 9.0, 30.0, 4.0), (130.0, -26.0, 20.0, 10.0, 24.0, -7.0),
            (80.0, 40.0, 14.0, 7.0, 26.0, 8.0), (285.0, -24.0, 14.0, 12.0, 22.0, 11.0)):
        patch = g.bump(lon0, lat0, wlon, wlat) * low
        u = u + du * patch
        v = v + dv * patch

    # --- humidity: relative humidity falls from the boundary layer upwards,
    # is higher in the tropics and over the sea, and is high in the storm
    # tracks and the convective regions. The stratosphere is dry.
    saturation = _saturation_humidity(temperature, p)
    rh = (0.30 + 0.60 * np.clip((sigma - 0.2) / 0.8, 0.0, 1.0) ** 1.2) \
        * (0.8 + 0.3 * np.cos(lat) ** 2)
    rh *= 1.0 - 0.55 * geo.desert * np.clip((sigma - 0.4) / 0.6, 0.0, 1.0)
    storm = np.exp(-(((np.abs(g.LAT) - 50.0) / 10.0) ** 2))
    layers = {
        # stratocumulus deck: eastern subtropical oceans, 850-950 hPa
        "stratocumulus": (g.bump(250.0, -20.0, 25.0, 12.0) + g.bump(330.0, 25.0, 25.0, 10.0)
                          + g.bump(230.0, 30.0, 30.0, 10.0)) * (1.0 - geo.land)
        * np.exp(-0.5 * ((sigma - 0.9) / 0.05) ** 2),
        # frontal cloud: the storm tracks, 450-800 hPa
        "frontal": storm * (0.5 + 0.5 * np.cos(3.0 * lon + 0.4)) * np.exp(
            -0.5 * (np.log(sigma / 0.65) / 0.35) ** 2),
        # tropical deep convection: moist through the depth of the column
        "deep": convective * np.clip(sigma - 0.15, 0.0, 1.0) ** 0.5,
    }
    cloudy = np.clip(sum(layers.values()), 0.0, 1.0)
    rh = rh + (0.97 - rh) * cloudy
    # Saturated mid-troposphere (500-750 hPa) in warm-conveyor-belt regions: the
    # environment of mid-level convection, which starts in moist air that is
    # lifted without a surface connection.
    conveyor = np.clip(g.bump(160.0, 33.0, 16.0, 7.0) + g.bump(320.0, 38.0, 16.0, 7.0)
                       + g.bump(100.0, 28.0, 14.0, 6.0), 0.0, 1.0) \
        * np.exp(-0.5 * (np.log(sigma / 0.62) / 0.18) ** 2)
    rh = rh + (0.98 - rh) * conveyor
    rh = np.where(p > 15000.0, np.clip(rh, 0.02, 0.99), 0.0)
    q = np.where(p > 15000.0, rh * saturation, 3.0e-6)
    q = np.clip(q, 3.0e-6, 0.035)

    # --- cloud water and ice, and their number concentrations.
    water_mass = (2.0e-4 * layers["stratocumulus"] + 1.2e-4 * layers["frontal"]
                  + 1.0e-4 * layers["deep"] * (sigma > 0.5))
    ice_mass = (6.0e-5 * layers["frontal"] * (temperature < 268.0)
                + 8.0e-5 * layers["deep"] * (temperature < 258.0)
                + 4.0e-5 * storm * (p < 35000.0) * (p > 15000.0) * (temperature < 238.0)
                + 4.0e-5 * convective * (p < 30000.0) * (p > 12000.0))
    liquid_allowed = temperature > 238.0
    qc = np.where(liquid_allowed, water_mass, 0.0)
    qi = np.where(temperature < 273.0, ice_mass, 0.0)
    # Mean volume radii 10 um (droplets, 1000 kg/m3) and 30 um (crystals, 500 kg/m3).
    droplet_mass = 4.0 / 3.0 * np.pi * (10.0e-6) ** 3 * 1000.0
    crystal_mass = 4.0 / 3.0 * np.pi * (30.0e-6) ** 3 * 500.0
    tracers = {"qc": qc, "qi": qi, "qnc": qc / droplet_mass, "qni": qi / crystal_mass}
    return _Atmosphere(p=p, ps=ps, u=u, v=v, temperature=temperature, q=q,
                       tracers=tracers)


def _aerosol_tracers(grid: _Grid, geo: _Geography, atmosphere: _Atmosphere,
                     rng) -> dict[str, np.ndarray]:
    """Aerosol and gas mixing ratios of plausible clean and polluted air.

    Mass mixing ratios [kg/kg] and number mixing ratios [1/kg]: sulfate, black
    and organic carbon over the polluted continents and the burning regions,
    sea salt over the oceans, dust over the deserts, a stratospheric sulfate
    layer, DMS over the ocean and SO2 near sources. A kg/kg of 1e-9 is about
    1.2 ug/m3 at the surface; the clean marine boundary layer holds about
    0.3 ug/m3 of sulfate and a polluted continental one 5-10 ug/m3.
    """
    from jcm.physics.aerosol.jam.microphysics.m7_data import M7_SPEC
    from jcm.physics.aerosol.jam.tracer_layout import gas_name, mass_name, number_name

    g, p, sigma = grid, atmosphere.p, atmosphere.p / atmosphere.ps
    ocean = 1.0 - np.clip(geo.land, 0.0, 1.0)
    pollution = np.clip(geo.industry, 0.0, 1.0)
    burning = geo.burning(0)
    # Boundary-layer weight (aerosol is trapped in the lowest ~2 km), free
    # troposphere, dust plume depth (to ~5 km), stratospheric sulfate layer.
    bl = np.clip(sigma, 0.0, 1.0) ** 6 + 0.04
    free = np.clip(sigma, 0.0, 1.0) ** 2.5
    plume = np.clip(sigma, 0.0, 1.0) ** 2.0
    junge = np.exp(-0.5 * (np.log(p / 7000.0) / 0.7) ** 2)
    spots = 0.6 + 0.8 * np.abs(g.noise(rng, 1.0))   # patchiness, 0.6 .. ~1.6

    mass: dict[tuple[str, str], np.ndarray] = {}
    mass[("so4", "ns")] = 2.0e-11 * bl * spots
    mass[("so4", "ks")] = (1.5e-10 + 1.5e-9 * pollution) * bl * spots + 1.0e-11 * junge
    mass[("so4", "as")] = ((3.0e-10 + 4.0e-9 * pollution + 4.0e-10 * ocean) * bl * spots
                           + 2.0e-9 * junge)
    mass[("so4", "cs")] = 5.0e-11 * bl * spots + 1.0e-10 * ocean * bl
    mass[("bc", "ks")] = (2.0e-11 + 3.0e-10 * pollution + 2.0e-10 * burning) * bl * spots
    mass[("bc", "ki")] = (3.0e-11 + 6.0e-10 * pollution + 3.0e-10 * burning) * bl * spots
    mass[("bc", "as")] = (1.0e-11 + 2.0e-10 * pollution + 1.5e-10 * burning) * bl * spots
    mass[("oc", "ks")] = (4.0e-11 + 4.0e-10 * pollution + 1.0e-9 * burning
                          + 1.5e-10 * geo.forest) * bl * spots
    mass[("oc", "ki")] = (5.0e-11 + 1.0e-9 * pollution + 2.0e-9 * burning) * bl * spots
    mass[("bc", "cs")] = (5.0e-12 + 5.0e-11 * pollution + 3.0e-11 * burning) * bl * spots
    mass[("oc", "as")] = (2.0e-11 + 2.0e-10 * pollution + 5.0e-10 * burning) * bl * spots
    mass[("oc", "cs")] = (1.0e-11 + 1.0e-10 * pollution + 1.0e-10 * burning) * bl * spots
    mass[("ss", "as")] = 3.0e-11 * ocean * bl * spots
    mass[("ss", "cs")] = 4.0e-10 * ocean * bl * spots
    dust = geo.desert * (0.5 + 0.5 * np.abs(g.noise(rng, 1.0)))
    mass[("du", "as")] = (1.0e-11 + 6.0e-10 * dust) * plume
    mass[("du", "cs")] = (2.0e-10 * free + 1.2e-8 * dust * plume)
    mass[("du", "ai")] = (5.0e-12 + 3.0e-10 * dust) * plume
    mass[("du", "ci")] = (5.0e-11 * free + 6.0e-9 * dust * plume)

    tracers: dict[str, np.ndarray] = {}
    for (species, mode), field in mass.items():
        tracers[mass_name(species, mode)] = field
    for mode in M7_SPEC.modes:
        count = np.zeros_like(p)
        for species in mode.species:
            density = M7_SPEC.species_props(species).density
            count += mass.get((species, mode.short), 0.0) / density * mode.number_factor
        # The nucleation mode holds freshly formed particles without much mass.
        tracers[number_name(mode.short)] = count if mode.short != "ns" else \
            count + 2.0e6 * bl * spots
    tracers[gas_name("so2")] = (1.0e-10 + 8.0e-9 * pollution + 3.0e-9 * burning) * bl * spots \
        + 2.0e-11 * free
    tracers[gas_name("dms")] = 1.2e-10 * ocean * bl * spots
    tracers[gas_name("h2so4")] = 1.0e-13 * np.clip(sigma, 0.0, 1.0) ** 2 * spots
    tracers[gas_name("soag")] = (2.0e-10 + 1.0e-9 * geo.forest) * bl * spots
    return tracers


def _initial_physics_state(model, grid: _Grid, geo: _Geography, rng):
    """A gridpoint :class:`~jcm.physics_interface.PhysicsState` to start the run from."""
    from jcm.physics_interface import PhysicsState

    atmosphere = _atmosphere(grid, geo, rng)
    aerosol = _aerosol_tracers(grid, geo, atmosphere, rng)
    # The geopotential of the dycore's own state: the bridge recomputes it from
    # the temperature, so the value is only a placeholder of the right shape.
    placeholder = model.dycore.to_physics_state(model.initial_state()).geopotential
    dtype = placeholder.dtype
    cast = lambda a: jnp.asarray(np.asarray(a, dtype=np.float64), dtype=dtype)  # noqa: E731

    required = {spec.name for spec in model.physics.required_tracers()}
    tracers = {**atmosphere.tracers, **aerosol}
    unknown = required - set(tracers)
    if unknown:
        raise ValueError(f"the world does not initialise the tracers {sorted(unknown)}")
    from jcm.constants import p0
    return PhysicsState(
        u_wind=cast(atmosphere.u), v_wind=cast(atmosphere.v),
        temperature=cast(atmosphere.temperature),
        specific_humidity=cast(atmosphere.q), geopotential=placeholder,
        normalized_surface_pressure=cast(atmosphere.ps / p0),
        tracers={name: cast(tracers[name]) for name in sorted(required)})


# ---------------------------------------------------------------------------
# Spin-up, cache, public interface
# ---------------------------------------------------------------------------

def _code_version() -> str:
    """Hash of this file, the jcm sources and the versions of its numerical dependencies."""
    import jcm

    digest = hashlib.sha256()
    digest.update(Path(__file__).read_bytes())
    root = Path(jcm.__file__).parent
    for path in sorted(root.rglob("*.py")):
        if not path.name.endswith("_test.py") and path.name != "conftest.py":
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    for package in ("jax", "jaxlib", "dinosaur", "jax-rrtmgp", "m7-jax", "flax"):
        try:
            digest.update(importlib.metadata.version(package).encode())
        except importlib.metadata.PackageNotFoundError:
            digest.update(package.encode())
    digest.update(f"{TRUNCATION}:{SPIN_UP_DEFAULT}".encode())
    return digest.hexdigest()[:16]


SPIN_UP_DEFAULT = 30


def _checkpoint_path(cache_dir: Path, spin_up_steps: int) -> Path:
    return Path(cache_dir) / f"parity_world_{_code_version()}_{spin_up_steps}steps.nc"


#: Branches of terms that this world cannot exercise, by ``(term, branch)``,
#: with the reason. ``tests/test_world.py`` expects every other branch to be
#: active.
IDLE_BRANCHES: dict[tuple[str, str], str] = {
    ("tiedtke_convection", "convective snow at the surface"):
        "convection in sub-freezing air stays shallow on the T21 grid and deep "
        "plumes melt their snow before the surface",
}


def _float32():
    """Have the aerosol terms run in float32, as the Metal path does.

    M7-JAX turns x64 on when its term is built unless it is told not to.
    """
    return _environment(M7_JAX_ENABLE_X64="0", JAM_MICROPHYSICS_ENABLE_X64="0")


def build_physics() -> Any:
    """Return the physics of the test world alone, which takes no spin-up."""
    with (tempfile.TemporaryDirectory(prefix="parity_world_") as scratch,
          _float32()):
        model = _build_model(Path(scratch))[0]
        jax.config.update("jax_enable_x64", False)
    return model.physics


def physics_of(overrides: list[str]) -> Any:
    """Return the physics of ``python -m jcm.main`` with these overrides."""
    from jcm import runners

    cfg = _compose(overrides)
    runners.apply_constants_overrides(cfg)
    with _float32():
        coords = runners.build_coords(cfg)
        physics = runners.build_physics(cfg, coords)
        physics.cache_coords(coords)
        jax.config.update("jax_enable_x64", False)
    return physics


def build(spin_up_steps: int = SPIN_UP_DEFAULT, cache_dir: Path | None = None) -> World:
    """Build the test world: model, forcing and the state after ``spin_up_steps`` steps.

    The model is built through jcm's own builders from the packaged
    ``t63-echam-jam`` recipe at T21, and the spin-up runs jcm's own loop. With
    ``cache_dir`` the run state is saved with jcm's checkpoint functions under a
    name that carries a hash of this file and of the jcm code, and reused.

    The spin-up is rounded up to a multiple of the radiation cadence so that
    the step after it solves radiation (:func:`is_radiation_step`).
    """
    from jcm.checkpoint import load_checkpoint, save_checkpoint

    with tempfile.TemporaryDirectory(prefix="parity_world_") as scratch:
        with _float32():
            model, grid, geo, rng = _build_model(Path(scratch))
            jax.config.update("jax_enable_x64", False)
            forcing = _build_forcing(model, grid, geo, rng)
        if jax.config.jax_enable_x64:
            raise RuntimeError("the world needs float32 (jax_enable_x64 is on)")

        steps = _round_up_to_cadence(spin_up_steps, radiation_cadence(model))
        path = _checkpoint_path(cache_dir, steps) if cache_dir is not None else None
        if path is not None and path.exists():
            model.bootstrap_state()
            load_checkpoint(model, path)
            return World(model=model, forcing=forcing, run_state=model.run_state)

        start = _initial_physics_state(model, grid, geo, rng)
        model.run(initial_state=start, forcing=forcing, save_interval=f"{steps * 12}min",
                  total_time=f"{steps * 12}min", output_averages=False)
        world = World(model=model, forcing=forcing, run_state=model.run_state)
        if path is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            save_checkpoint(model, path, run_state=world.run_state)
        return world


def _radiation_term(model):
    return next(t for t in model.physics.terms if t.name == "rrtmgp_radiation")


def radiation_cadence(model) -> int:
    """Steps between radiation solves: ``round(radiation_interval / dt)``."""
    interval = float(_radiation_term(model).params.get_value().radiation_interval)
    return max(1, round(interval / float(model.dt_si.m))) if interval > 0 else 1


def _round_up_to_cadence(steps: int, cadence: int) -> int:
    """Smallest multiple of ``cadence`` that is at least ``steps`` (and at least one)."""
    return max(cadence, -(-int(steps) // cadence) * cadence)


def is_radiation_step(world: World) -> bool:
    """Whether the step :func:`physics_inputs` describes solves radiation.

    The radiation term solves when its own step counter, carried in
    ``RadiationData.step``, is a multiple of the cadence; other steps reuse the
    last solve, which would leave the radiation kernel untested.
    """
    step = int(world.run_state.physics["radiation"].step)
    return step % radiation_cadence(world.model) == 0


def physics_inputs(world: World) -> dict[str, Any]:
    """Keyword arguments of ``physics.compute_tendencies`` for the next step.

    The state is what the model's own step hands the physics (the dynamics
    state converted to gridpoint and limited), the forcing is selected for the
    step's date, and the carry is the run state's.
    """
    from jcm.date import DateData
    from jcm.physics_interface import verify_state

    model, run_state = world.model, world.run_state
    state = verify_state(model.dycore.to_physics_state(run_state.dynamics))
    forcing = world.forcing.select(
        DateData(run_state.time, run_state.step, float(model.dt_si.m)))
    carry = run_state.physics
    if model._dycore_field_names:
        # Fields the dycore hands the physics each step (omega, ...), under the
        # plumbing key the model's own step uses.
        carry = {**carry, "_dycore_fields": model.dycore.physics_fields(
            run_state.dynamics, model.dycore.to_physics_state(run_state.dynamics))}
    return {"state": state, "forcing": forcing, "terrain": model.terrain,
            "prev_physics_data": carry}
