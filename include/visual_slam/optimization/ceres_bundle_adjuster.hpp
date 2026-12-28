#pragma once

#include "visual_slam/interfaces/bundle_adjuster.hpp"

namespace visual_slam
{

/** Schur-complement bundle adjustment. */
class CeresBundleAdjuster final : public IBundleAdjuster
{
public:
  std::optional<BundleSummary> solve(BundleProblem & problem) const override;
};

}  // namespace visual_slam
