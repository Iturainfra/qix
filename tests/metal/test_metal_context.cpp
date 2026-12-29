#include <gtest/gtest.h>
#include <sys/mman.h>
#include <unistd.h>

#include "csrc/metal/metal_context.h"

using namespace tnd::metal;

TEST(MetalContext, RunsAKernelTwiceInOrderOverMappedMemory) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  const size_t page = getpagesize();
  void *mem = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  ASSERT_NE(mem, MAP_FAILED);
  Buffer b = ctx->wrap_no_copy(mem, page, &err);
  ASSERT_TRUE(b) << err;
  auto s = ctx->new_stream();
  for (int add : {3, 4}) {
    s->set_pipeline(ctx->pipeline("selftest.metal", "selftest_add", {FunctionConstant::Int(0, add)}));
    s->set_buffer(b.at(4), 0);
    s->dispatch_threads({8}, {8});
    s->barrier();
  }
  ASSERT_TRUE(s->wait(&err)) << err;
  const int *v = static_cast<const int *>(mem);
  EXPECT_EQ(v[0], 0);
  EXPECT_EQ(v[1], 7);
  EXPECT_EQ(v[8], 7);
  EXPECT_EQ(v[9], 0);
}

TEST(MetalContext, RefusesAnUnalignedMappingAndNamesABrokenKernel) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  alignas(16) static char small[64];
  EXPECT_FALSE(ctx->wrap_no_copy(small + 1, 32, &err));
  EXPECT_NE(err.find("page size"), std::string::npos);
  EXPECT_THROW(ctx->pipeline("selftest.metal", "no_such_kernel"), std::runtime_error);
}
