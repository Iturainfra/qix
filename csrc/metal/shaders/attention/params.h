#pragma once
// Argument blocks of the attention kernels. attention.cpp (C++) and attention.metal (MSL) both include
// this file, so the layout has one definition. Fields are 32-bit int or float only: both compilers lay
// them out the same way, with no padding.

// rope: x and out [n, heads, head_dim].
struct RopeParams {
  int n;
  int heads;
  int head_dim;
  float base;
};

// norm_rope: x [n, heads, head_dim]. The kv_ form also needs the pool's shape. pairs is read only when fewer
// than head_dim / 2 pairs rotate.
struct NormRopeParams {
  int n;
  int heads;
  int head_dim;
  float eps;
  int block_size;
  int num_blocks;
  int pairs;
};

// kv_write: k and v [n, kv_heads, head_dim] into one layer's K and V planes.
struct KvWriteParams {
  int n;
  int kv_heads;
  int head_dim;
  int block_size;
  int num_blocks;
  int pad0;
  int pad1;
  int pad2;
};

// paged_attention. The K and V planes are bound as their own buffers, already moved to the layer.
struct AttnParams {
  int rows;         // rows of the batch
  int max_blocks;   // row stride of block_table
  int tokens;       // query tokens
  int heads;        // query heads
  int kv_heads;
  int block_size;
  int num_blocks;   // block ids outside [0, num_blocks) read as no key
  int splits;       // decode: parts per (row, kv head); each takes a run of neighbouring keys
  int tile_tokens;  // prefill: query tokens per threadgroup
  float scale_log2; // log2(e) / sqrt(head_dim): scores are kept in base 2
  int window;       // read only by the windowed pipelines: a query at position p reads p - window + 1 .. p
};
