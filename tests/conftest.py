"""Run the kernels in the CPU emulator unless the machine has an Apple GPU."""

import os
import sys

if sys.platform != "darwin":
    os.environ.setdefault("JCM_METAL_EMULATE", "1")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
