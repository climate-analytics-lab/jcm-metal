"""The emulator runs small kernels whose answers are known."""

import mlx.core as mx
import numpy as np
import pytest

from jcm_metal import emulator

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _run(source, inputs, shape, *, names=("a",), grid=None, group=(1, 1, 1),
         dtype=mx.float32, header=HEADER):
    kernel = emulator.Kernel(name="probe", input_names=names,
                             output_names=["out"], source=source, header=header)
    out, = kernel(inputs=inputs, grid=grid or (int(np.prod(shape)), 1, 1),
                  threadgroup=group, output_shapes=[shape], output_dtypes=[dtype])
    return np.array(out)


def test_elementwise_kernel_with_scalar_header_function_and_table():
    header = HEADER + """
    constant float TABLE[2] = {10.0f, 20.0f};
    inline float shifted(float x, float s) { return exp(x) + s; }
    """
    a = np.linspace(-1, 1, 6, dtype=np.float32)
    out = _run("uint i = thread_position_in_grid.x;"
               "out[i] = shifted(a[i], s) + TABLE[i % 2];",
               [mx.array(a), mx.array(2.0)], (6,), names=("a", "s"), header=header)
    np.testing.assert_allclose(
        out, np.exp(a) + 2 + np.array([10, 20] * 3), rtol=1e-6)


def test_shape_arguments_and_grid_that_does_not_divide():
    a = mx.zeros((3, 5))
    out = _run("uint3 p = thread_position_in_grid;"
               "out[p.y * a_shape[1] + p.x] = 10 * p.y + p.x;",
               [a], (3, 5), grid=(5, 3, 1), group=(2, 2, 1))
    np.testing.assert_array_equal(out, [[10 * j + i for i in range(5)]
                                        for j in range(3)])


def test_threadgroup_memory_and_barrier():
    """Each thread reads what its neighbour wrote before the barrier."""
    out = _run("""
        threadgroup float shared[4];
        uint l = thread_position_in_threadgroup.x;
        shared[l] = a[thread_position_in_grid.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out[thread_position_in_grid.x] = shared[(l + 1) % 4];
    """, [mx.arange(8, dtype=mx.float32)], (8,), group=(4, 1, 1))
    np.testing.assert_array_equal(out, [1, 2, 3, 0, 5, 6, 7, 4])


def test_simd_sum_is_over_groups_of_32():
    out = _run("out[thread_position_in_grid.x] = simd_sum(a[thread_position_in_grid.x]);",
               [mx.arange(80, dtype=mx.float32)], (80,), group=(80, 1, 1))
    groups = [np.arange(0, 32), np.arange(32, 64), np.arange(64, 80)]
    np.testing.assert_array_equal(
        out, np.concatenate([np.full(len(g), g.sum()) for g in groups]))


def test_unwritten_output_is_nan():
    out = _run("if (thread_position_in_grid.x == 0) out[0] = a[0];",
               [mx.ones(2)], (2,))
    assert out[0] == 1 and np.isnan(out[1])


def test_bad_source_names_the_kernel():
    with pytest.raises(RuntimeError, match="'probe' does not compile"):
        _run("out[0] = not_a_metal_function(a[0]);", [mx.ones(1)], (1,))
