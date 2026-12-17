# Design

## The problem

jcm's physics is one JAX program for every machine. On some machines it can be made much
faster by hand, at the price of a second implementation: here, tens of thousands of lines of
Metal. Keeping that in jcm would make every jcm change answer for a machine its CI does not
have. Keeping it outside raises the opposite risk: jcm changes a formula, the copy does not,
and a Mac quietly computes a different climate.

So the design has two parts: a small hook that lets a package take over the run without jcm
knowing anything about the machine, and a way for the package to know, kernel by kernel,
whether it still matches the jcm it finds installed.

## The hook

jcm defines `RunBackend` (`jcm/run_backends.py`): a name, `unsupported_reason(model, request)`
and `run(model, request)`, which returns what jcm's own loop returns. Packages register one
under the entry-point group `jcm.run_backends`. jcm keeps everything around the loop: argument
checks, output, checkpoints, provenance, derivatives.

The whole loop is the unit because that is where the time goes on this machine: a kernel is
quick, but copying thirty tracers between JAX and MLX around each one is not, and an XLA `while`
loop on `jax-mps` synchronises with the host on every iteration. A package for a machine
without those costs can be much smaller: `run` may simply swap some terms for faster ones and
call jcm's own loop.

## Mirrors

A **mirror** is this package's implementation of one jcm `PhysicsTerm` class.
`jcm_metal.loop.staged` goes through the terms in jcm's order. Terms with a mirror in use run as
kernels; the terms between them are compiled as JAX. Anything can be missing: with no mirrors
at all the loop still runs jcm's physics, only as JAX.

A mirror is used for a term only if

1. the term is exactly the class it was written for, not a subclass;
2. it supports the term's configuration (`unsupported` says why not);
3. the jcm code it copies has not changed since they were compared;
4. the parameters it was not seen to follow have their usual values;
5. the mirrors it takes GPU-side results from are in use.

## Avoiding drift

| How the two can part | What catches it |
|---|---|
| a formula changes in jcm | fingerprint: the kernel steps aside |
| a coefficient or table changes in jcm's source | the same; module-level data is hashed too |
| a user sets a parameter the kernel ignores | pinned parameters: the kernel steps aside |
| a term gains an option | fingerprint, since its code changed |
| jcm's run loop or dynamics change | the loop has a fingerprint too; the backend declines |
| a jcm term starts to read a field the GPU kept back | fingerprints of the terms the loop makes assumptions about |
| a kernel was wrong from the start | the parity check, on every push |
| the same kernel, but only when another has stepped aside | the parity check without each kernel in turn |

**Fingerprints.** Nobody lists what a kernel copies. The parity check traces jcm's model step and
records which functions of jcm, jax-rrtmgp, m7-jax and dinosaur run inside each term, and hashes
each one's syntax tree without comments, docstrings, annotations and formatting, along with the
module-level data it names. The hashes are in `jcm_metal/reference.lock.json`.

**The lock is evidence.** Only `jcm-metal parity --write-lock` writes it, and only for mirrors that
agreed with jcm in that run, alone and all together.

**Parameters are nudged, one at a time.** `jcm-metal parameters` changes each numeric parameter of
each term by a few percent and checks that the kernel's output moves as jcm's does. One that does not
(a number typed into the Metal source), or that has no effect in the test world, is recorded as
pinned, with its value: a model that sets it to something else runs that term as JAX.

**A stale kernel steps aside.** At start-up the fingerprints are compared with the installed jcm,
which takes a second or two and no tracing. A kernel whose reference changed is not used. That is
the safe direction: the alternative, pinning an exact jcm version, would stop every user at each
jcm release for changes that mostly do not matter, and would still say nothing about a jcm
checked out from source. `JCM_METAL_STALE=warn` overrides it for development.

**Parity needs no Mac.** Metal's shading language is C++ with a small library, so
`jcm_metal.emulator` compiles each kernel's own source as C++ and runs the thread grid on a CPU,
with fibers for threadgroup barriers. JAX and MLX both run on the CPU too, so what is compared is
the real loop with its real hand-offs. Each kernel runs by itself with the others as JAX, then all
together, for one physics step and for a dozen steps of the run loop.

**What counts as agreeing is measured.** The physics is full of thresholds, and rounding tips
some: disturb the inputs of jcm's own step in the last digit and hundreds of columns change in the
third digit, a few altogether. A tolerance wide enough for that would hide a wrong coefficient. So
jcm's step is repeated with disturbed inputs, and a kernel passes if no more columns stray than do
then, and if the *mean* difference, in which rounding cancels, is as small as it is then: about
1e-6 of the field. That catches a coefficient wrong in the fifth digit. A field that has to differ is
declared on the mirror, with the reason (`not_compared`, `accepted_bias`), and the lock repeats it.

**jcm's development branch is checked nightly.** If a fingerprint changed and parity still holds,
the lock is refreshed. If not, an issue says which kernel, which functions and which fields.

**One kernel stepping aside must not mislead the others.** With every kernel in use, some keep
results on the GPU and leave zeros in the diagnostics, knowing that only other kernels read them. As
soon as one steps aside they all hand back complete fields (`Selection.complete`). The parity check
runs the step without each kernel in turn to prove it.

### What this does not catch

- The GPU's own arithmetic: rounding of `exp` and `pow`, fast-math reordering, memory limits. That
  needs a Mac, and so does any statement about speed.
- Code paths the test world does not reach. A fingerprint covers every function that ran, and a
  kernel branch that never ran is neither compared nor fingerprinted.
- Data files: a changed look-up table in a netCDF file is not source code. Kernels read such tables
  through the jcm term, so they get the new values.

## Reusing this for another machine

`jcm_metal/mirror/` has the registry, fingerprints and lock and imports nothing of Metal or of the
rest of the package (a test enforces it); `jcm_metal/parity/world.py` is a jcm model with something
for every process to do. A package for another machine would start from those two and bring its own
mirrors, its own way of running them, and its own entry in `jcm.run_backends`. If a second one
appears, they should move into a package of their own.

## Layout

| | |
|---|---|
| `backend.py` | what jcm calls |
| `runtime.py` | the only module that knows the device: array transfer, kernel creation, emulation switch |
| `loop/run.py` | the time loop: clock, forcing, averaging, carry |
| `loop/staged.py` | one physics step |
| `kernels/`, `radiation/` | mirrors (`x.py`) and their Metal source (`x_metal.py`) |
| `dycore/` | the semi-Lagrangian step |
| `mirror/` | registry, fingerprints, lock |
| `parity/` | test world and comparison |
| `emulator/` | Metal on a CPU |
