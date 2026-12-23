#ifndef INFINI_OPS_CUDA_MEAN_POOL_KV_KERNEL_H_
#define INFINI_OPS_CUDA_MEAN_POOL_KV_KERNEL_H_

#include <cassert>

#include "base/mean_pool_kv.h"
#include "native/cuda/ops/mean_pool_kv/kernel.cuh"

namespace infini::ops {

template <typename Backend>
class CudaMeanPoolKv : public MeanPoolKv {
 public:
  using MeanPoolKv::MeanPoolKv;

  void operator()(const Tensor input, const int64_t block_size,
                  Tensor out) const override {
    if (output_size_ == 0) return;
    assert(block_size == static_cast<int64_t>(block_size_));
    constexpr unsigned int kBlockSize = 256;
    const unsigned int grid = static_cast<unsigned int>(
        (output_size_ + kBlockSize - 1) / kBlockSize);
    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    MeanPoolKvKernel<Backend><<<grid, kBlockSize, 0, stream>>>(
        reinterpret_cast<const float*>(input.data()),
        reinterpret_cast<float*>(out.data()), batch_size_, seq_len_,
        num_heads_, head_dim_, pooled_len_, block_size_, input_strides_[0],
        input_strides_[1], input_strides_[2], input_strides_[3], output_size_);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MEAN_POOL_KV_KERNEL_H_
