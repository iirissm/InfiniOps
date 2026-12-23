#ifndef INFINI_OPS_BASE_MEAN_POOL_KV_H_
#define INFINI_OPS_BASE_MEAN_POOL_KV_H_

#include <cassert>
#include <cstdint>
#include <limits>

#include "operator.h"

namespace infini::ops {

/// Mean-pool consecutive sequence tokens in a strided [B, N, G, D] K/V tensor.
/// The final partial block is divided by its actual token count.
class MeanPoolKv : public Operator<MeanPoolKv> {
 public:
  MeanPoolKv(const Tensor input, const int64_t block_size, Tensor out)
      : input_shape_{input.shape()},
        input_strides_{input.strides()},
        out_shape_{out.shape()},
        out_strides_{out.strides()},
        dtype_{input.dtype()},
        batch_size_{input.size(0)},
        seq_len_{input.size(1)},
        num_heads_{input.size(2)},
        head_dim_{input.size(3)},
        block_size_{ValidateBlockSize(block_size)},
        pooled_len_{input.size(1) == 0
                        ? 0
                        : 1 + (input.size(1) - 1) / block_size_},
        output_size_{out.numel()} {
    assert(block_size > 0 && "MeanPoolKv block_size must be positive");
    assert(input.ndim() == 4 &&
           "MeanPoolKv input must have shape [B, N, G, D]");
    assert(out.ndim() == 4 && "MeanPoolKv output must be rank 4");
    assert(dtype_ == DataType::kFloat32 &&
           out.dtype() == DataType::kFloat32 &&
           "MeanPoolKv currently supports float32 only");
    assert(input.device() == out.device() &&
           "MeanPoolKv input and output devices must match");
    assert(input_shape_[0] == out_shape_[0] &&
           input_shape_[2] == out_shape_[2] &&
           input_shape_[3] == out_shape_[3] &&
           out_shape_[1] == pooled_len_ &&
           "MeanPoolKv output shape must be [B, ceil(N/block), G, D]");
    assert(out.IsContiguous() &&
           "MeanPoolKv output must be contiguous");
  }

  virtual void operator()(const Tensor input, const int64_t block_size,
                          Tensor out) const = 0;

  template <typename TensorLike>
  static auto MakeReturnValue(const TensorLike& input, int64_t block_size) {
    assert(block_size > 0 && "MeanPoolKv block_size must be positive");
    auto input_shape = input.shape();
    assert(input_shape.size() == 4 &&
           "MeanPoolKv input must have shape [B, N, G, D]");
    auto out_shape = input_shape;
    out_shape[1] = input_shape[1] == 0
                       ? 0
                       : 1 + (input_shape[1] - 1) / block_size;
    return TensorLike::Empty(out_shape, input.dtype(), input.device());
  }

 protected:
  static Tensor::Size ValidateBlockSize(int64_t block_size) {
    assert(block_size > 0 && "MeanPoolKv block_size must be positive");
    return static_cast<Tensor::Size>(block_size);
  }

  Tensor::Shape input_shape_;
  Tensor::Strides input_strides_;
  Tensor::Shape out_shape_;
  Tensor::Strides out_strides_;
  DataType dtype_;
  Tensor::Size batch_size_;
  Tensor::Size seq_len_;
  Tensor::Size num_heads_;
  Tensor::Size head_dim_;
  Tensor::Size block_size_;
  Tensor::Size pooled_len_;
  Tensor::Size output_size_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_MEAN_POOL_KV_H_
