"""Keeping a second implementation of jcm's physics honest.

A package tuned for one machine re-implements parts of jcm, its *mirrors*, and
jcm goes on changing. This subpackage holds what it takes to know whether a
mirror still matches its reference, and nothing here knows which machine the
mirrors are for:

- :mod:`~jcm_metal.mirror.registry`: which mirror stands for which jcm class,
  and whether it may be used for a given model;
- :mod:`~jcm_metal.mirror.fingerprint`: a hash of the jcm code a mirror copies;
- :mod:`~jcm_metal.mirror.lock`: the record of the jcm code each mirror was last
  compared against, and the rule for what to do when it has changed.

``docs/design.md`` explains how they work together.
"""
