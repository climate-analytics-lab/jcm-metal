"""Names the kernels and the run loop share are used on both sides.

Kernels pass GPU arrays and flags on within a step through a context, and add
to sums that the loop turns into means. Both are dictionaries with string
keys, so a misspelt or forgotten key is not an error by itself: the reader
takes its slower or its empty path. These tests read the source.
"""

import re
from pathlib import Path

import jcm_metal

SOURCE = "\n".join(path.read_text() for path in
                   Path(jcm_metal.__file__).parent.rglob("*.py"))

_CONTEXT = r"(?:mlx_ctx|ctx|mlx_bridge)"
_SUMS = r"(?:mlx_out3d_accum|accum)"
_KEY = r'\(?\s*"(\w+)"'


def _keys(*patterns):
    return {key for pattern in patterns for key in re.findall(pattern, SOURCE)}


def test_every_context_key_a_kernel_reads_is_set_somewhere():
    read = _keys(rf"{_CONTEXT}\.(?:get|pop){_KEY}", rf'"(\w+)" in {_CONTEXT}\b')
    assert len(read) > 30, "the pattern no longer matches the source"
    set_somewhere = _keys(rf'{_CONTEXT}\["(\w+)"\]\s*=',
                          rf"{_CONTEXT}\.setdefault{_KEY}", r'"(\w+)":')
    assert sorted(read - set_somewhere) == []


def test_every_sum_a_kernel_keeps_becomes_a_mean():
    summed = _keys(rf'{_SUMS}\["(\w+)"\]\s*=')
    assert len(summed) > 8, "the pattern no longer matches the source"
    averaged = _keys(rf"mean_mx\.get{_KEY}", r'mean_mx\["(\w+)"\]',
                     r'"(\w+)" in mean_mx')
    assert sorted(summed - averaged) == []
