#ifndef INFINI_OPS_MOORE_MEAN_POOL_KV_KERNEL_H_
#define INFINI_OPS_MOORE_MEAN_POOL_KV_KERNEL_H_

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/mean_pool_kv/kernel.h"

namespace infini::ops {

template <>
class Operator<MeanPoolKv, Device::Type::kMoore>
    : public CudaMeanPoolKv<Runtime<Device::Type::kMoore>> {
 public:
  using CudaMeanPoolKv<Runtime<Device::Type::kMoore>>::CudaMeanPoolKv;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MOORE_MEAN_POOL_KV_KERNEL_H_
