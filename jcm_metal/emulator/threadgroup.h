// Metal threadgroups on a CPU: each Metal thread of a group is a fiber, and the
// whole group runs on one OS thread. A fiber runs until its next
// synchronisation point and then yields, so every live fiber has reached the
// barrier before any passes it, which is what a barrier promises.
#pragma once
#include "metal_shim.h"

namespace jcm_emu {
static const size_t STACK_BYTES = 1 << 20;
static const uint SIMD_WIDTH = 32;  // of every Apple GPU

struct Fiber {
  ucontext_t context;
  std::unique_ptr<char[]> stack;
  bool done;
  float value;
  uint index;
};
static thread_local std::vector<Fiber> fibers;
static thread_local std::vector<float> sums;
static thread_local uint active;
static thread_local int current;
static thread_local ucontext_t scheduler;
static thread_local void (*entry)(uint);

void sync_point() { swapcontext(&fibers[current].context, &scheduler); }

// Two synchronisation points: everyone deposits, then everyone reads the sum
// over its own SIMD group.
float simd_sum(float v) {
  uint me = fibers[current].index, group = me / SIMD_WIDTH;
  fibers[current].value = v;
  sync_point();
  float s = 0;
  for (uint i = 0; i < active; ++i)
    if (!fibers[i].done && i / SIMD_WIDTH == group) s += fibers[i].value;
  sums[me] = s;
  sync_point();
  return sums[me];
}

static void trampoline() {
  entry(fibers[current].index);
  fibers[current].done = true;
}

// Run ``body(i)`` for every thread ``i < n`` of one threadgroup.
static void run_group(uint n, void (*body)(uint)) {
  if (fibers.size() < n) fibers.resize(n);
  sums.assign(n, 0.0f);
  active = n;
  entry = body;
  for (uint i = 0; i < n; ++i) {
    Fiber &f = fibers[i];
    if (!f.stack) f.stack.reset(new char[STACK_BYTES]);
    getcontext(&f.context);
    f.context.uc_stack.ss_sp = f.stack.get();
    f.context.uc_stack.ss_size = STACK_BYTES;
    f.context.uc_link = &scheduler;
    f.done = false;
    f.index = i;
    makecontext(&f.context, trampoline, 0);
  }
  for (uint live = n; live;) {
    live = 0;
    for (uint i = 0; i < n; ++i) {
      if (fibers[i].done) continue;
      current = i;
      swapcontext(&scheduler, &fibers[i].context);
      if (!fibers[i].done) ++live;
    }
  }
}
}  // namespace jcm_emu
