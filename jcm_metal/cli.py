"""``jcm-metal``: compare the kernels with jcm and keep the lock file.

``parity``
    Run every mirror (or those named) against jcm, alone and all together, and
    print the fields that differ. ``--leave-one-out`` adds a round without each
    mirror in turn, the state a model is in when jcm has outrun that one.
    ``--write-lock`` records the jcm code each passing mirror was compared with.
    Exits with an error if any round fails.
``parameters``
    Nudge every parameter of every mirrored term and list those the kernel does
    not follow. ``--write-lock`` pins them to their present values. Slow.
``status``
    Say which mirrors the installed jcm has left behind, and why. Reads source
    files only, so it takes seconds.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import os
import sys
import time
from pathlib import Path
from typing import Any

import jax


def _versions() -> dict[str, str]:
    """Return what the mirrors were compared with, for a reader of the lock."""
    from jcm_metal.parity.check import PACKAGES

    found = {}
    for package, distribution in zip(
            PACKAGES, ("jcm", "jax-rrtmgp", "m7-jax", "dinosaur")):
        try:
            found[package] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            found[package] = "not installed as a distribution"
    return found


def parity(args: argparse.Namespace) -> int:
    """Run the parity check."""
    from jcm_metal.parity import check, world

    if args.cache:
        # jcm's step takes minutes to compile and is the same every time.
        jax.config.update("jax_compilation_cache_dir", str(args.cache / "xla"))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)
    print("building the test world ...", flush=True)
    built = world.build(cache_dir=args.cache)
    print("running jcm's own physics step, and again with disturbed inputs ...",
          flush=True)
    reference = check.Reference(built)
    names = args.only or sorted(reference.present)
    unknown = set(names) - set(reference.present)
    if unknown:
        print(f"no such mirror here: {sorted(unknown)}; there are "
              f"{sorted(reference.present)}")
        return 2
    errors = {}
    for name in names:
        error = _round(reference, name, {name}, args)
        if error is not None:
            errors[name] = error
    # A mirror that differs, and those that need it, are left out of use, so the
    # combinations to check are of the others.
    failed = [name for name in names if name not in errors]
    together = reference.without(*failed)
    combinations = {} if args.only else {"all together": together}
    if args.leave_one_out:
        combinations |= {f"all but {name}": reference.without(*failed, name)
                         for name in names if name in together}
    broken = [label for label, group in combinations.items()
              for window in (False, True)
              if not _round(reference, label, group, args, window,
                            as_run=label == "all together")]
    if args.write_lock and broken:
        print("lock not written: the mirrors do not agree in combination")
    elif args.write_lock:
        _write_lock(reference, errors)
    return 1 if failed or broken else 0


def _round(reference, label: str, group: set[str], args,
           window: bool = False, as_run: bool = False) -> Any:
    """Check the mirrors ``group`` in use together and print the outcome.

    One physics step, or with ``window`` the run loop over a dozen. Returns the
    field that is closest to failing, or ``None`` if one fails.
    """
    from jcm_metal.parity.check import release_compiled_code
    from jcm_metal.parity.compare import Field

    release_compiled_code()
    label += " over 12 steps" if window else ""
    start = time.perf_counter()
    try:
        fields = (reference.check_window if window else reference.check)(
            group, as_run)
    except Exception as error:  # noqa: BLE001 - report it and go on
        if args.verbose:
            raise
        print(f"ERROR   {label}: {type(error).__name__}: {error}", flush=True)
        return None
    wrong = [field for field in fields if field.severity > 1]
    worst = fields[0] if fields else Field("no fields")
    needs = sorted(reference.with_needs(group) - group)
    print(f"{'DIFFERS' if wrong else 'ok     '} {label}"
          + (f" (with {', '.join(needs)})" if needs else "")
          + (f": {len(wrong)} of {len(fields)} fields" if wrong
             else f": closest to failing {worst}")
          + f" [{time.perf_counter() - start:.0f} s]", flush=True)
    for field in (fields if args.verbose else wrong)[:args.fields]:
        print("        ", field, flush=True)
    return None if wrong else worst


def _write_lock(reference, errors) -> None:
    from jcm_metal.mirrors import REGISTRY
    from jcm_metal.parity import check

    updates = {}
    for name, code in check.references(reference.world).items():
        if name not in errors and name not in REGISTRY.relied_on:
            continue
        updates[name] = {**REGISTRY.lock.entries.get(name, {}), "reference": code}
        if name in errors:
            updates[name]["closest_to_failing"] = str(errors[name])
            mirror = reference.present[name]
            for declared, value in (
                    ("not_compared", mirror.not_compared),
                    ("accepted", {field: dataclasses.asdict(limit) for field, limit
                                  in mirror.accepted.items()})):
                updates[name].pop(declared, None)
                if value:
                    updates[name][declared] = value
    REGISTRY.lock.write(updates, compared_with=_versions())
    print(f"wrote {len(updates)} entries to {REGISTRY.lock.path}")


def parameters(args: argparse.Namespace) -> int:
    """Audit which parameters the kernels follow."""
    from jcm_metal.mirrors import REGISTRY
    from jcm_metal.parity import check, parameters, world

    reference = check.Reference(world.build(cache_dir=args.cache))
    updates = {}
    for name in args.only or sorted(reference.present):
        pinned = {}
        for parameter, value, verdict in parameters.audit(reference, name):
            print(f"{name}.{parameter}: {verdict}", flush=True)
            if verdict != parameters.FOLLOWS:
                pinned[parameter] = value
        if name in REGISTRY.lock.entries:
            entry = {k: v for k, v in REGISTRY.lock.entries[name].items()
                     if k != "pinned"}
            updates[name] = {**entry, **({"pinned": pinned} if pinned else {})}
    if args.write_lock:
        REGISTRY.lock.write(updates, compared_with=_versions())
    return 0


def status(_args: argparse.Namespace) -> int:
    """Report which mirrors are current."""
    from jcm_metal.mirrors import load_all

    registry = load_all()
    stale = 0
    for name in sorted({c.name for c in registry.mirrors.values()}
                       | set(registry.relied_on)):
        changed = registry.lock.changed(name)
        if changed:
            stale += 1
            print(f"CHANGED  {name}")
            for item in changed:
                print(f"           {item}")
        elif changed is None:
            stale += 1
            print(f"UNKNOWN  {name}: never compared")
        else:
            print(f"current  {name}")
    return 1 if stale else 0


def main(argv: list[str] | None = None) -> int:
    """Run the command line."""
    if sys.platform != "darwin":
        os.environ.setdefault("JCM_METAL_EMULATE", "1")
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    parser = argparse.ArgumentParser(
        prog="jcm-metal", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, run, text in (
            ("parity", parity, "compare the kernels with jcm"),
            ("parameters", parameters, "find parameters the kernels ignore")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--only", nargs="+", metavar="MIRROR")
        command.add_argument("--write-lock", action="store_true")
        command.add_argument("--cache", type=Path, default=None,
                             help="directory that keeps the spun-up test world")
        command.set_defaults(run=run)
    command = commands.choices["parity"]
    command.add_argument("--leave-one-out", action="store_true")
    command.add_argument("--fields", type=int, default=12,
                         help="how many differing fields to print")
    command.add_argument("--verbose", action="store_true",
                         help="print fields of passing mirrors; raise on errors")
    command = commands.add_parser("status", help="list mirrors jcm has outrun")
    command.set_defaults(run=status)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
