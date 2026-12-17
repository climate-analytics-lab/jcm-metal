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
4. the term is configured as it was then, except for settings the mirror is known to follow;
5. the mirrors it takes GPU-side results from are in use.

## Avoiding drift

| How the two can part | What catches it |
|---|---|
| a formula changes in jcm | fingerprint: the kernel steps aside |
| a coefficient or table changes in jcm's source | the same; module-level data is hashed too |
| a user sets a parameter or an option the kernel was never compared at | the recorded settings: the kernel steps aside |
| a term gains an option | fingerprint, since its code changed; the option is also not in the record |
| jcm's run loop or dynamics change | they have fingerprints too; the backend declines |
| a run can ask for something new | the backend declines a request with a field it does not know |
| a term that runs as JAX starts to read a field the GPU kept back, or a new term does | those terms have fingerprints as well: the kernels hand everything back |
| a kernel was wrong from the start | the parity check, on every push |
| the same kernel, but only when another has stepped aside | the parity check without each kernel in turn, nightly and before a lock is written |

**Fingerprints.** Nobody lists what a kernel copies. The parity check traces jcm's model step and
records which functions of jcm, jax-rrtmgp, m7-jax and dinosaur run inside each term, and hashes
each one's syntax tree without comments, docstrings, annotations and formatting. Names count by what
they stand for: constants by value, and imports, partials and tables of functions by the statement
that makes them; what a run puts in a module's caches is left out. The hashes are in `jcm_metal/reference.lock.json`.

**The lock is evidence.** Only `jcm-metal parity --write-lock` writes it, and only for mirrors that
agreed with jcm in that run, alone and all together.

**What was compared is a configuration, not only code.** The lock also holds every parameter and
option each term had in the comparison. A kernel may be right for those and wrong for others: a
number typed into the Metal source, an option it ignores. So at run time a setting with another value
makes the kernel step aside, unless it is known to follow. `jcm-metal parameters` finds that out for
real-valued parameters: it changes each by a few percent and checks that the kernel's output moves as
jcm's does. For the rest (options, level indices) the mirror can declare it, with a reason
(`follows`). Tables and other arrays are not recorded; kernels read them through the jcm term.

**A stale kernel steps aside.** At start-up the fingerprints are compared with the installed jcm,
which takes about a second and no tracing. A kernel whose reference changed is not used. That is
the safe direction: the alternative, pinning an exact jcm version, would stop every user at each
jcm release for changes that mostly do not matter, and would still say nothing about a jcm
checked out from source. `JCM_METAL_STALE=warn` overrides it for development.

**Parity needs no Mac.** Metal's shading language is C++ with a small library, so
`jcm_metal.emulator` compiles each kernel's own source as C++ and runs the thread grid on a CPU,
with fibers for threadgroup barriers. JAX and MLX both run on the CPU too, so what is compared is
the real loop with its real hand-offs. Each kernel runs by itself with the others as JAX, then all
together, for one physics step and for a dozen steps of the run loop. (One kernel at a time gets the
single step only. The run loop's own options, such as observers and snapshots, are compared on a
small model by the tests.)

**What counts as agreeing is measured.** The physics is full of thresholds, and rounding tips some:
disturb the inputs of jcm's own step in the last digit and hundreds of columns change in the third
digit, a few altogether. A tolerance wide enough for that would hide a wrong coefficient. So jcm's
step is repeated with disturbed inputs, and a kernel passes if about as many columns stray as do
then, and if the *mean* difference, in which rounding cancels, is about what rounding makes it. A
kernel that needs others is compared with a step that has those and not itself, so that it cannot
hide behind what they declare. A field that has to differ is declared on the mirror, with the reason
(`not_compared`, `accepted`), and the lock repeats it.

How much more than rounding is allowed (`Limits` in `parity/compare.py`) comes from counting false
alarms. For the step and for the window, 24 disturbed runs of jcm and 17 with all kernels were each
judged against four others, drawn again and again. With these limits no draw with the kernels
failed. About one in fifty of jcm against itself did, for the step, through rare outliers in three
sums of the aerosol budget: a lone `budget_ptend_*` just over its limit may be no fault. The
disturbances are the same in every run, so running it again on the same machine does not tell. What
the limits cannot see is the price: a mean error below 2e-5 of the field in a single step, or 1e-4
in the dozen steps of the run loop, where rounding has time to grow; and an error confined to one
column in a hundred, or two in the run loop.

**jcm's development branch is checked nightly.** If a fingerprint or a default changed and parity still
holds, the lock is refreshed. If not, an issue says which kernel, which functions and which fields.
A new release of jax-rrtmgp, m7-jax or dinosaur is treated the same way. `compared-with.txt` keeps
the versions of the last comparison, and ordinary CI installs those, so that a change elsewhere
does not fail a push here.

**A trial on a real change.** [jax-gcm#1287](https://github.com/climate-analytics-lab/jax-gcm/pull/1287)
(gradient robustness, 22 source files) is the first change of jcm that kernels here had to cope with.
Against a lock from before it, `status` named the four kernels whose code it touched (convection,
two-moment clouds, M7, aerosol optics) with the functions, and the two options it added to the clouds
that change results. No other kernel was named because of it. Parity then held for all of them without a change to a
kernel, as it should for a change that at default settings is about derivatives only.

**One kernel stepping aside must not mislead the others.** With every kernel in use, some keep
results on the GPU and leave NaNs in the diagnostics, knowing that only other kernels read them. As
soon as one steps aside they all hand back complete fields (`Selection.complete`). The same goes when
the model has a term without a kernel that was not there, or not the same, in the comparison. The
parity check runs the step without each kernel in turn to prove it.

### What this does not catch

- The GPU's own arithmetic: rounding of `exp` and `pow`, fast-math reordering, memory limits. That
  needs a Mac, and so does any statement about speed.
- Code paths the test world does not reach. A fingerprint covers every function that ran, and a
  kernel branch that never ran is neither compared nor fingerprinted.
- Data files: a changed look-up table in a netCDF file is not source code. Kernels read such tables
  through the jcm term, so they get the new values.
- A parameter changed on a physics object that has already run. jcm compiles the values of the first
  run into its own loop and warns about such a change; the kernels keep their first values too.

And one thing it catches too eagerly: physical constants are compared by their live value, so
overriding one (`constants.grav=...`) makes the kernels that read it step aside. No check has shown
that they follow it.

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
| `mirrors.py` | this package's registry, and what its run loop asks of a mirror |
| `cli.py` | the `jcm-metal` command |
| `runtime.py` | the only module that knows the device: array transfer, kernel creation, emulation switch |
| `loop/run.py` | the time loop: clock, forcing, averaging, carry |
| `loop/staged.py` | one physics step |
| `kernels/`, `radiation/` | mirrors (`x.py`) and their Metal source (`x_metal.py`) |
| `dycore/` | the semi-Lagrangian step |
| `mirror/` | registry, fingerprints, settings, lock |
| `parity/` | test world and comparison |
| `emulator/` | Metal on a CPU |
