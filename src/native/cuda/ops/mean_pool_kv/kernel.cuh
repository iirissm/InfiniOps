#ifndef INFINI_OPS_CUDA_MEAN_POOL_KV_KERNEL_CUH_
#define INFINI_OPS_CUDA_MEAN_POOL_KV_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

namespace infini::ops {

template <typename Backend>
__global__ void MeanPoolKvKernel(
    const float* __restrict__ input, float* __restrict__ output,
    size_t batch_size, size_t seq_len, size_t num_heads, size_t head_dim,
    size_t pooled_len, size_t block_size, ptrdiff_t stride_b,
    ptrdiff_t stride_n, ptrdiff_t stride_g, ptrdiff_t stride_d,
    size_t output_size) {
  const size_t output_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (output_index >= output_size) return;

  size_t remainder = output_index;
  const size_t d = remainder % head_dim;
  remainder /= head_dim;
  const size_t g = remainder % num_heads;
  remainder /= num_heads;
  const size_t pooled_index = remainder % pooled_len;
  const size_t b = remainder / pooled_len;
  if (b >= batch_size) return;

  const size_t start = pooled_index * block_size;
  const size_t count = (seq_len - start < block_size) ? seq_len - start
                                                       : block_size;
  float sum = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const ptrdiff_t offset = static_cast<ptrdiff_t>(b) * stride_b +
                             static_cast<ptrdiff_t>(start + i) * stride_n +
                             static_cast<ptrdiff_t>(g) * stride_g +
                             static_cast<ptrdiff_t>(d) * stride_d;
    sum += input[offset];
  }
  output[output_index] = sum / static_cast<float>(count);
}

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MEAN_POOL_KV_KERNEL_CUH_
