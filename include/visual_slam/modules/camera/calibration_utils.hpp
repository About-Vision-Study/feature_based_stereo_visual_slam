#pragma once

#include <cmath>
#include <vector>

#include <opencv2/core.hpp>

namespace visual_slam::util::calibration
{

inline bool validProjectionMatrix(const cv::Mat & projection)
{
  return !projection.empty() && projection.rows == 3 && projection.cols == 4 &&
         projection.type() == CV_64F;
}

inline bool matFromVector(
  const std::vector<double> & values, int rows,
  int columns, cv::Mat & output)
{
  if (values.size() != static_cast<size_t>(rows * columns)) {
    output.release();
    return false;
  }

  output.create(rows, columns, CV_64F);
  for (int i = 0; i < rows * columns; ++i) {
    output.at<double>(i / columns, i % columns) =
      values[static_cast<size_t>(i)];
  }
  return true;
}

inline bool distCoeffsFromVector(
  const std::vector<double> & values,
  cv::Mat & output)
{
  if (values.empty()) {
    output.release();
    return false;
  }

  output.create(1, static_cast<int>(values.size()), CV_64F);
  for (size_t i = 0; i < values.size(); ++i) {
    output.at<double>(0, static_cast<int>(i)) = values[i];
  }
  return true;
}

inline cv::Mat newCameraMatrixFromProjection(const cv::Mat & projection)
{
  return projection(cv::Rect(0, 0, 3, 3)).clone();
}

inline cv::Size sizeFromVector(const std::vector<double> & values)
{
  if (values.size() < 2) {
    return {};
  }
  return cv::Size(
    static_cast<int>(std::lround(values[0])),
    static_cast<int>(std::lround(values[1])));
}

}  // namespace visual_slam::util::calibration
