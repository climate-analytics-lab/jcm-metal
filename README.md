# jcm-metal

Apple Metal run loop and physics kernels for [jcm](https://github.com/climate-analytics-lab/jax-gcm),
the climate model written in JAX.

jcm runs on a Mac through the `jax-mps` backend, but slowly. This package replaces
its time loop and most of the column physics with hand-written Metal kernels, and
leaves everything else to jcm. It is a **prototype**, and also a worked example of
how a package can optimise jcm for one machine without forking it.

```bash
pip install git+https://github.com/climate-analytics-lab/jcm-metal
python -m jcm.main +configuration=t63-echam-jam
```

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

STATUS_PLACEHOLDER
