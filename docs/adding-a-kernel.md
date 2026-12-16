# Adding or updating a kernel

## A new kernel

1. **Write a mirror** in `jcm_metal/kernels/`, for one jcm `PhysicsTerm` class:

   ```python
   from jcm_metal.mirrors import TermMirror, register
   from jcm_metal.runtime import metal_kernel, mx

   @register
   class SimpleDragMirror(TermMirror):
       """Rayleigh drag, one kernel over all cells."""

       reference = "jcm.physics.some.module:SimpleDrag"

       def __init__(self, term):
           super().__init__(term)
           self.kernel = metal_kernel(name="simple_drag", ...)

       @classmethod
       def unsupported(cls, term):
           if term.implicit:
               return "the implicit form has no kernel"
           return None

       def __call__(self, *, vec_state, acc_u, dyn_diag, **step):
           ...
   ```

   `jcm_metal.mirrors.TermMirror` documents the arguments. Read every parameter from
   `self.term` and every constant from `jcm.constants` when the kernel is launched. A
   number typed into the Metal source is the kind of copy that goes wrong unseen.

2. **Compare it:** `jcm-metal parity --only SimpleDrag`. There is no test to write: the
   check runs jcm's own physics step on a synthetic world, once with and once without the
   kernel, and compares every tendency and diagnostic. If your process does nothing in
   that world, add what it needs to `jcm_metal/parity/world.py`.

3. **Record it:** `jcm-metal parity --write-lock`, and commit `reference.lock.json` with the
   kernel.

## A kernel jcm has outrun

`jcm-metal status` lists the functions that changed. Look at the change in jcm, then:

- `jcm-metal parity` still passes: the change did not affect the values (a refactoring, a
  derivative). `--write-lock` records the new code.
- it fails: port the change to the kernel, until it passes.

`JCM_METAL_STALE=warn` uses outdated kernels anyway, to time or debug one.

The nightly job does the first of these by itself and opens an issue for the second.
