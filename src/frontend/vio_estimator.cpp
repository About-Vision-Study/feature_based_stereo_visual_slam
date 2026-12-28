#include "visual_slam/frontend/vio_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace visual_slam
{

VioEstimator::VioEstimator(const Params & params, const CameraRig & rig, const IVioOptimizer & optimizer)
: params_(params),
  rig_(rig),
  optimizer_(optimizer),
  body_from_imu_(opticalInBody() * rig.front().optical_from_imu)
{
  params_.window_size = std::max(2, params_.window_size);
}

void VioEstimator::addImu(const ImuSample & sample)
{
  imu_.add(sample);
}

bool VioEstimator::initialize(double stamp_sec)
{
  constexpr double kLevelingWindowS = 0.5;
  if(!imu_.covers(stamp_sec, stamp_sec))
  {
    return false;
  }
  imu_.dropBefore(stamp_sec - kLevelingWindowS);
  Eigen::Vector3d mean_accel = Eigen::Vector3d::Zero();
  for(const auto & sample : imu_.between(std::max(stamp_sec - kLevelingWindowS, imu_.earliestStamp()), stamp_sec))
  {
    mean_accel += sample.accel;
  }

  // Level with gravity, then turn the viewing direction of the camera to +x.
  Eigen::Matrix3d R = Eigen::Quaterniond::FromTwoVectors(mean_accel, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const Eigen::Vector3d forward = R * body_from_imu_.linear().transpose() * Eigen::Vector3d::UnitX();
  R = Eigen::AngleAxisd(-std::atan2(forward.y(), forward.x()), Eigen::Vector3d::UnitZ()) * R;

  VioFrame first;
  first.stamp_sec = stamp_sec;
  first.state.pose.linear() = R;
  first.state.pose.translation() = R * body_from_imu_.linear().transpose() * body_from_imu_.translation();
  window_ = VioWindow{};
  window_.gravity = {0.0, 0.0, -params_.gravity_m_s2};
  window_.frames = {first};

  Eigen::Matrix<double, 17, 1> sigma;
  sigma << Eigen::Matrix<double, 6, 1>::Constant(1.0e-3), Eigen::Vector3d::Constant(params_.init_velocity_sigma),
      Eigen::Vector3d::Constant(params_.init_gyro_bias_sigma), Eigen::Vector3d::Constant(params_.init_accel_bias_sigma),
      Eigen::Vector2d::Constant(params_.init_gravity_sigma);
  window_.prior.states = {first.state};
  window_.prior.gravity = window_.gravity;
  window_.prior.jacobian = sigma.cwiseInverse().asDiagonal();
  window_.prior.residual = Eigen::VectorXd::Zero(sigma.size());
  current_is_keyframe_ = false;
  return true;
}

bool VioEstimator::initialized() const
{
  return !window_.frames.empty();
}

bool VioEstimator::predict(double stamp_sec)
{
  // The current frame hangs on the last keyframe; a frame that did not become one is replaced together with its observations.
  const bool replace = !current_is_keyframe_ && window_.frames.size() > 1;
  const VioFrame & keyframe = replace ? window_.frames[window_.frames.size() - 2] : window_.frames.back();
  if(stamp_sec <= keyframe.stamp_sec || !imu_.covers(keyframe.stamp_sec, stamp_sec))
  {
    return false;
  }
  VioFrame next;
  next.id = keyframe.id + 1;
  next.stamp_sec = stamp_sec;
  next.imu = preintegrate(keyframe, stamp_sec);
  next.state = next.imu.predict(keyframe.state, window_.gravity);
  if(replace)
  {
    removeObservationsOfCurrent();
    window_.frames.pop_back();
  }
  window_.frames.push_back(next);
  current_is_keyframe_ = false;
  return true;
}

std::vector<VioEstimator::Match> VioEstimator::update(const std::vector<Match> & matches)
{
  // The first solve is robust only; the second one runs without the outliers of the first.
  constexpr int kPasses = 2;
  const VioWindow backup = window_;
  std::vector<Match> inliers = matches;
  for(const auto & [index, observation] : matches)
  {
    window_.landmarks[index].observations.push_back(observation);
  }
  for(int pass = 0; pass < kPasses; ++pass)
  {
    const size_t required =
        std::max(static_cast<size_t>(params_.min_inliers), static_cast<size_t>(params_.min_inlier_ratio * static_cast<double>(matches.size())));
    const bool solved = inliers.size() >= required && optimizer_.solve(window_);
    inliers = solved ? removeOutliers(inliers) : std::vector<Match>{};
    if(inliers.size() < required)
    {
      window_ = backup;
      return {};
    }
  }
  return inliers;
}

std::vector<VioEstimator::Match> VioEstimator::removeOutliers(const std::vector<Match> & matches)
{
  std::vector<Eigen::Isometry3d> imu_from_world;
  for(const auto & frame : window_.frames)
  {
    imu_from_world.push_back(frame.state.pose.inverse());
  }
  const size_t first_id = window_.frames.front().id;
  for(auto & landmark : window_.landmarks)
  {
    const auto is_outlier = [&](const Observation & observation) {
      const RigCamera & camera = rig_[observation.view];
      const Eigen::Vector3d optical = camera.optical_from_imu * (imu_from_world[observation.keyframe_id - first_id] * landmark.position);
      if(!(optical.z() > 1e-3))
      {
        return true;
      }
      const Eigen::Vector3d residual = camera.stereo.projectOptical(optical) - observation.pixel;
      const double right = std::isfinite(residual.z()) ? residual.z() : 0.0;
      return residual.head<2>().squaredNorm() + right * right > params_.outlier_chi2 * observation.sigma_px * observation.sigma_px;
    };
    landmark.observations.erase(std::remove_if(landmark.observations.begin(), landmark.observations.end(), is_outlier), landmark.observations.end());
  }
  std::vector<Match> inliers;
  std::copy_if(matches.begin(), matches.end(), std::back_inserter(inliers), [this](const Match & match) {
    const auto & observations = window_.landmarks[match.first].observations;
    return !observations.empty() && observations.back().keyframe_id == match.second.keyframe_id;
  });
  return inliers;
}

void VioEstimator::removeObservationsOfCurrent()
{
  const size_t id = currentId();
  for(auto & landmark : window_.landmarks)
  {
    if(!landmark.observations.empty() && landmark.observations.back().keyframe_id == id)
    {
      landmark.observations.pop_back();
    }
  }
}

void VioEstimator::keepAsKeyframe(const std::vector<MapPoint> & new_landmarks)
{
  auto & landmarks = window_.landmarks;
  landmarks.erase(std::remove_if(landmarks.begin(), landmarks.end(), [](const MapPoint & landmark) { return landmark.observations.empty(); }), landmarks.end());
  landmarks.insert(landmarks.end(), new_landmarks.begin(), new_landmarks.end());
  if(window_.frames.size() > static_cast<size_t>(params_.window_size))
  {
    optimizer_.marginalizeOldest(window_);
  }
  current_is_keyframe_ = true;
  imu_.dropBefore(window_.frames.back().stamp_sec);
}

ImuPreintegration VioEstimator::preintegrate(const VioFrame & from, double to_sec) const
{
  return ImuPreintegration(imu_.between(from.stamp_sec, to_sec), from.state.gyro_bias, from.state.accel_bias, params_.noise);
}

const VioWindow & VioEstimator::window() const
{
  return window_;
}

int VioEstimator::windowSize() const
{
  return params_.window_size;
}

size_t VioEstimator::currentId() const
{
  return window_.frames.back().id;
}

Eigen::Isometry3d VioEstimator::cameraToWorld(const VioFrame & frame) const
{
  return frame.state.pose * body_from_imu_.inverse();
}

Eigen::Isometry3d VioEstimator::worldToCamera() const
{
  return cameraToWorld(window_.frames.back()).inverse();
}

}  // namespace visual_slam
