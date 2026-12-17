# jcm-metal

Apple Metal run loop and physics kernels for [jcm](https://github.com/climate-analytics-lab/jax-gcm),
the climate model written in JAX.

jcm runs on a Mac through the `jax-mps` backend, but slowly. This package replaces
its time loop and most of the column physics with hand-written Metal kernels, and
leaves everything else to jcm. It is a **prototype**, and also a worked example of
how a package can optimise jcm for one machine without forking it.

```bash
pip install "jcm[m7] @ git+https://github.com/climate-analytics-lab/jax-gcm@dev"
pip install git+https://github.com/climate-analytics-lab/jcm-metal
python -m jcm.main +configuration=t63-echam-jam
```

The first line installs jcm's development branch. This package plugs into
[`jcm.run_backends`](https://github.com/climate-analytics-lab/jax-gcm/blob/dev/docs/source/design/run_backends.md),
which no release up to 3.1.0 has: with one of those it does nothing.

Installing is all there is to do: jcm finds the package through an entry point and
uses it when it supports the model and the machine. `run.backend=jax` turns it off,
`run.backend=metal` insists on it and says why if it cannot be used. The output file
records which kernels ran.

## Does it still compute what jcm computes?

Each kernel is a second implementation of something in jcm, and jcm keeps changing.
So for every kernel `reference.lock.json` records a fingerprint of the jcm code it
was last compared with, and:

- **if jcm's code for a process has changed since, that kernel is not used.** The
  process runs as jcm wrote it, with a warning naming the functions that changed.
  Being out of date costs speed, not correctness.
- **the comparison needs no Mac.** The kernels' own Metal source is compiled as C++ and
  run on a CPU, so ordinary CI compares every kernel with jcm.

```bash
jcm-metal status                 # which kernels has the installed jcm left behind?
jcm-metal status --run +configuration=t63-echam-jam   # which would this run use?
jcm-metal parity                 # compare every kernel with jcm
jcm-metal parity --write-lock    # ... and record the jcm code they agree with
```

[docs/design.md](docs/design.md) explains the design and its limits;
[docs/adding-a-kernel.md](docs/adding-a-kernel.md) is the recipe for a new kernel or
for one that jcm has outrun.

## What is supported

The `t63-echam-jam` family: ECHAM physics with RRTMGP radiation, two-moment clouds and
M7 aerosol, on the dinosaur dynamical core with semi-Lagrangian transport, in float32.
Derivatives, sharded runs and other compositions use jcm's own loop.

## State of this prototype

- **Agreement with jcm** is checked in the CPU emulator, on a synthetic T21 model in
  which every process is active: each kernel alone, all together, and all but one, for
  one step and for twelve steps of the run loop.
- **At T63**, `python -m jcm.main +configuration=t63-echam-jam` was run for three hours from a
  spun-up January state with and without this package (emulated, float32), and with jcm alone
  and gravity changed by one part in a million. The package changes the output as much as that
  does: the median over 387 fields is 0.29 % of a field's RMS either way. The few fields that
  differ more are residues: air without cloud water, modes without particles.
- **Speed on a Mac has not been measured since the kernels moved here.** The code they come
  from ([jax-gcm#1283](https://github.com/climate-analytics-lab/jax-gcm/pull/1283)) ran
  `t63-echam-jam` at 106 simulated days per hour on a 10-core Apple M4, against 2.3 for
  jcm's own loop on the same GPU and 1.6 on its CPU. Nor has the emulator been compared
  with a real Apple GPU ([jax-gcm#1288](https://github.com/climate-analytics-lab/jax-gcm/issues/1288)).
- `compared-with.txt` has the jcm commit and the library versions this version was compared
  with, as pip requirements. With others some kernels may step aside.

On a Mac, first run `jcm-metal parity`, which then uses the real kernels, and after that
jcm's `tools/benchmark.py --preset t63-echam-jam --f32 --gpu 0 --days 6`.

