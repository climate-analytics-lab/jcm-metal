"""Apple Metal run loop and physics kernels for jcm.

Installing the package is enough: it registers itself under jcm's
``jcm.run_backends`` entry point and ``Model(run_backend="auto")`` uses it on a
Mac whose GPU it supports. See ``docs/design.md``.
"""

__version__ = "0.1.0.dev0"
