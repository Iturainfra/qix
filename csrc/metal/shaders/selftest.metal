#include <metal_stdlib>
using namespace metal;

constant int kAdd [[function_constant(0)]];

kernel void selftest_add(device int *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += kAdd; }
