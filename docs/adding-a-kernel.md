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

   Each field that differs is printed with the number of columns that stray and the mean
   difference (`bias`), next to what is allowed, which is what rounding alone does to jcm.
   Many stray columns and a small bias is usually a threshold; a bias in every column is
   usually a coefficient. `parity --only A B` finds a fault in the hand-off between two kernels.

   If a difference is right, say so on the mirror, with the evidence. `not_compared` names
   fields the kernel may leave different, such as a value nothing reads. `accepted` raises
   the limits of a field where the kernel only rounds more, or rounds one way; show that by
   comparing both sides with jcm in float64. Both are copied to the lock file.

3. **Check that its parameters are read:** `jcm-metal parameters --only SimpleDrag` changes
   each real-valued parameter of the term in turn and looks for the same change in the kernel's
   result. With another value of one that the kernel does not follow, or of any option, the term
   runs as jcm's code. If the kernel is right for every value of an option, say so with `follows`
   on the mirror: level indices that depend on the grid need this.

4. **Record it:** `jcm-metal parity --write-lock`, then `jcm-metal parameters --write-lock`, and
   commit `reference.lock.json` with the kernel.

## A kernel jcm has outrun

`jcm-metal status` lists the functions that changed. Look at the change in jcm, then:

- `jcm-metal parity` still passes: the change did not affect the values (a refactoring, a
  derivative). `parity --write-lock` records the new code, and `parameters --write-lock` then
  audits the kernels whose record changed.
- it fails: port the change to the kernel, until it passes.

`JCM_METAL_STALE=warn` uses outdated kernels anyway, to time or debug one.

The nightly job does the first of these by itself and opens an issue for the second.
