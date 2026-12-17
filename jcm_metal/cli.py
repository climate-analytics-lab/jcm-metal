"""``jcm-metal``: compare the kernels with jcm and keep the lock file.

``parity``
    Run every mirror (or those named) against jcm, alone and all together, and
    print the fields that differ. ``--leave-one-out`` adds a round without each
    mirror in turn, the state a model is in when jcm has outrun that one.
    ``--write-lock`` records the jcm code and the settings each passing mirror was
    compared with. Exits with an error if any round fails.
``parameters``
    Nudge every real-valued parameter of every mirrored term and list those the
    kernel does not follow. With ``--write-lock`` the lock records those it does
    follow, so that they may be changed, and only the mirrors that have no such
    record for the present jcm code are audited. Slow.
``status``
    Say which mirrors the installed jcm has left behind, and why. Reads source
    files only, so it takes seconds. ``--settings`` also builds the physics of the
    test world, to see whether jcm's defaults are what they were.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import importlib.util
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax

from jcm_metal.mirror.settings import settings


def _versions() -> dict[str, str]:
    """Return what the mirrors were compared with, for a reader of the lock."""
    from jcm_metal.parity.check import PACKAGES

    found = {}
    for package, distribution in zip(
            PACKAGES, ("jcm", "jax-rrtmgp", "m7-jax", "dinosaur")):
        try:
            found[package] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            found[package] = "source tree"
        # jcm's version number is the same for months of its development.
        commit = _commit(package, distribution)
        if commit:
            found[package] += f", commit {commit}"
    return found


def _commit(package: str, distribution: str) -> str | None:
    """Return the git commit ``package`` is imported or was installed from."""
    module = Path(importlib.util.find_spec(package).origin)

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(module.parent), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    try:
        # Not the commit of a repository that merely contains the environment.
        git("ls-files", "--error-unmatch", module.name)
        return git("rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        source = importlib.metadata.distribution(distribution).read_text(
            "direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    return json.loads(source or "{}").get("vcs_info", {}).get("commit_id")


def parity(args: argparse.Namespace) -> int:
    """Run the parity check."""
    if args.only and args.write_lock:
        # The lock also vouches for the loop and for the mirrors in combination.
        print("--write-lock takes a comparison of all mirrors; leave out --only")
        return 2
    from jcm_metal.parity import check, world

    if args.cache:
        # jcm's step takes minutes to compile and is the same every time.
        jax.config.update("jax_compilation_cache_dir", str(args.cache / "xla"))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)
    print("building the test world ...", flush=True)
    built = world.build(cache_dir=args.cache)
    check.release_memory()
    print("running jcm's own physics step, and again with disturbed inputs ...",
          flush=True)
    reference = check.Reference(built)
    names = args.only or sorted(reference.present)
    unknown = set(names) - set(reference.present)
    if unknown:
        print(f"no such mirror here: {sorted(unknown)}; there are "
              f"{sorted(reference.present)}")
        return 2
    passed = {}
    for name in names:
        closest = _round(reference, name, {name}, args)
        if closest is not None:
            passed[name] = closest
    # A mirror that differs, and those that need it, are left out of use, so the
    # combinations to check are of the others.
    failed = [name for name in names if name not in passed]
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
        _write_lock(reference, passed)
    return 1 if failed or broken else 0


def _round(reference, label: str, group: set[str], args,
           window: bool = False, as_run: bool = False) -> Any:
    """Check the mirrors ``group`` in use together and print the outcome.

    One physics step, or with ``window`` the run loop over a dozen. A single mirror
    is judged by what it changes, with those it needs in use before and after.
    Returns the field that is closest to failing, or ``None`` if one fails.
    """
    from jcm_metal.parity.check import release_memory
    from jcm_metal.parity.compare import Field

    release_memory()
    label += " over 12 steps" if window else ""
    start = time.perf_counter()
    try:
        if len(group) == 1:
            fields = reference.check_alone(*group)
        else:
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


def _write_lock(reference, passed: dict[str, Any]) -> None:
    """Record what the mirrors that ``passed`` were compared with.

    The other entries, of the code outside the mirrors, are evidence only once
    all the mirrors have agreed in combination.
    """
    from jcm_metal.mirrors import REGISTRY
    from jcm_metal.parity import check

    terms = {REGISTRY.lock_name(t): t for t in reference.physics.terms}
    updates = {}
    for name, code in check.references(reference.world).items():
        mirror = reference.present.get(name)
        if mirror is None:
            updates[name] = {"reference": code}
            continue
        if name not in passed:
            continue
        entry = updates[name] = {"reference": code}
        before = REGISTRY.lock.entries.get(name, {})
        # What the audit found holds for the code it was made with.
        if "follows" in before and before["reference"] == code:
            entry["follows"] = before["follows"]
        entry["settings"] = {
            key: value for key, value in settings(terms[name]).items()
            if key not in entry.get("follows", ())}
        entry["closest_to_failing"] = str(passed[name])
        if mirror.not_compared:
            entry["not_compared"] = mirror.not_compared
        if mirror.accepted:
            entry["accepted"] = {field: dataclasses.asdict(limit)
                                 for field, limit in mirror.accepted.items()}
    REGISTRY.lock.write(updates, compared_with=_versions())
    print(f"wrote {len(updates)} entries to {REGISTRY.lock.path}")


def parameters(args: argparse.Namespace) -> int:
    """Audit which parameters the kernels follow."""
    from jcm_metal.mirrors import REGISTRY
    from jcm_metal.parity import check, parameters, world

    reference = check.Reference(world.build(cache_dir=args.cache))
    entries = REGISTRY.lock.entries
    names = args.only or sorted(reference.present)
    if args.write_lock:
        # The record extends a comparison with the jcm code of today.
        current = [name for name in names if REGISTRY.lock.changed(name) == ()]
        for name in sorted(set(names) - set(current)):
            print(f"{name}: not audited, run parity --write-lock first")
        names = [name for name in current
                 if args.only or "follows" not in entries[name]]
    for name in names:
        check.release_memory()
        verdicts = {}
        for parameter, verdict in parameters.audit(reference, name):
            print(f"{name}.{parameter}: {verdict}", flush=True)
            verdicts[parameter] = verdict
        if args.write_lock:
            follows = sorted(p for p, verdict in verdicts.items()
                             if verdict == parameters.FOLLOWS)
            term = next(t for t in reference.physics.terms
                        if REGISTRY.lock_name(t) == name)
            # One at a time, as the whole audit takes long.
            REGISTRY.lock.write({name: {
                **entries[name], "follows": follows,
                "settings": {key: value for key, value in settings(term).items()
                             if key not in follows}}},
                compared_with=_versions())
    return 0


def _status_of_run(registry, overrides: list[str]) -> int:
    """Report which processes of a run would use a kernel."""
    from jcm_metal.parity import world

    logging.disable(logging.WARNING)  # the same reasons, in another form
    physics = world.physics_of(overrides)
    selection = registry.select(physics)
    for term in physics.terms:
        name = registry.lock_name(term)
        reason = selection.skipped.get(name) or selection.unfamiliar.get(name)
        if selection.get(term) is not None:
            print(f"kernel   {name}")
        else:
            print(f"jax      {name}" + (f": {reason}" if reason else ""))
    return 0 if selection.complete else 1


def status(args: argparse.Namespace) -> int:
    """Report which mirrors are current."""
    from jcm_metal.mirrors import load_all

    registry = load_all()
    if args.run_of:
        return _status_of_run(registry, args.run_of)
    terms = {}
    if args.settings:
        from jcm_metal.parity import world

        terms = {registry.lock_name(t): t for t in world.build_physics().terms}
    stale = 0
    for name in sorted({c.name for c in registry.mirrors.values()}
                       | registry.relied_on | set(registry.lock.entries)
                       | set(terms)):
        changed = registry.lock.changed(name)
        mirror = registry.for_term(terms.get(name))
        setting = mirror and registry.settings_reason(mirror, terms[name])
        if changed is None:
            print(f"UNKNOWN  {name}: never compared")
        elif changed or setting:
            print(f"CHANGED  {name}")
            for item in (*changed, *([setting] if setting else [])):
                print(f"           {item}")
        else:
            print(f"current  {name}")
            continue
        # One that is not in the test world has nothing to become stale.
        stale += changed is not None or name in terms
    if stale:
        print(f"compared with {registry.lock.compared_with}\ninstalled     {_versions()}")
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
    command.add_argument("--settings", action="store_true",
                         help="also compare jcm's default settings (a minute)")
    command.add_argument("--run", nargs="+", metavar="OVERRIDE", dest="run_of",
                         help="say instead which processes of this run of jcm.main "
                              "would use a kernel: +configuration=t63-echam-jam")
    command.set_defaults(run=status)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
