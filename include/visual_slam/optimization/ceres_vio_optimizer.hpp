#pragma once

#include "visual_slam/core/geometry.hpp"
#include "visual_slam/interfaces/vio_optimizer.hpp"

namespace visual_slam
{

/** Sliding-window VIO solved with Schur elimination of the landmarks. */
class CeresVioOptimizer final : public IVioOptimizer
{
public:
  struct Params
  {
    /** Robust kernel width of the whitened visual residual. */
    double huber_k{1.5};
    int max_iterations{6};
  };

  CeresVioOptimizer(const Params & params, const ImuNoise & noise, const CameraRig & rig);

  bool solve(VioWindow & window) const override;
  void marginalizeOldest(VioWindow & window) const override;

private:
  struct Graph;

  Params params_;
  ImuNoise noise_;
  const CameraRig & rig_;
};

}  // namespace visual_slam
