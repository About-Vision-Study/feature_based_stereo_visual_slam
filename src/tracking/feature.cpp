#include "visual_slam/tracking/feature.hpp"

#include <algorithm>
#include <cmath>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>

namespace visual_slam::tracking
{

namespace
{
bool imageToGray8(const sensor_msgs::msg::Image & msg, cv::Mat & gray)
{
  cv_bridge::CvImageConstPtr cv_ptr;
  try {
    cv_ptr = cv_bridge::toCvCopy(msg);
  } catch (const cv_bridge::Exception &) {
    return false;
  }

  const cv::Mat & img = cv_ptr->image;
  const std::string & enc =
    cv_ptr->encoding.empty() ? std::string(msg.encoding) : std::string(cv_ptr->encoding);

  if (sensor_msgs::image_encodings::isMono(enc)) {
    if (enc == sensor_msgs::image_encodings::TYPE_16UC1 || img.depth() == CV_16U) {
      img.convertTo(gray, CV_8UC1, 1.0 / 256.0);
    } else {
      gray = img;
      if (gray.type() != CV_8UC1) {
        gray.convertTo(gray, CV_8UC1);
      }
    }
  } else if (enc == sensor_msgs::image_encodings::BGR8 || enc == sensor_msgs::image_encodings::BGR16) {
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    if (gray.depth() != CV_8U) {
      gray.convertTo(gray, CV_8UC1);
    }
  } else if (enc == sensor_msgs::image_encodings::RGB8 || enc == sensor_msgs::image_encodings::RGB16) {
    cv::cvtColor(img, gray, cv::COLOR_RGB2GRAY);
    if (gray.depth() != CV_8U) {
      gray.convertTo(gray, CV_8UC1);
    }
  } else if (enc == sensor_msgs::image_encodings::BGRA8) {
    cv::cvtColor(img, gray, cv::COLOR_BGRA2GRAY);
  } else if (enc == sensor_msgs::image_encodings::RGBA8) {
    cv::cvtColor(img, gray, cv::COLOR_RGBA2GRAY);
  } else {
    const int channels = img.channels();
    const int depth = img.depth();
    if (channels == 1 && depth == CV_8U) {
      gray = img;
    } else if (channels == 3 && depth == CV_8U) {
      cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    } else if (channels == 4 && depth == CV_8U) {
      cv::cvtColor(img, gray, cv::COLOR_BGRA2GRAY);
    } else {
      return false;
    }
  }

  return !gray.empty() && gray.type() == CV_8UC1;
}
}  // namespace

Feature::Feature(int min_feature_count) : min_feature_count_(min_feature_count)
{
  orb_ = cv::ORB::create(std::max(1000, min_feature_count_ * 3));
}

bool Feature::extractLeft(
  const sensor_msgs::msg::Image & msg, std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors,
  cv::Mat & grayscale_8u_out)
{
  grayscale_8u_out.release();
  cv::Mat gray;
  if (!imageToGray8(msg, gray)) {
    return false;
  }
  grayscale_8u_out = gray;
  orb_->detectAndCompute(gray, cv::noArray(), keypoints, descriptors);
  return !keypoints.empty() && !descriptors.empty();
}

bool Feature::extractStereo(
  const sensor_msgs::msg::Image & left_msg, const sensor_msgs::msg::Image & right_msg,
  std::vector<cv::KeyPoint> & keypoints_left, std::vector<cv::KeyPoint> & keypoints_right, cv::Mat & descriptors_left,
  cv::Mat & descriptors_right, cv::Mat & grayscale_left_8u_out, cv::Mat & grayscale_right_8u_out)
{
  grayscale_left_8u_out.release();
  grayscale_right_8u_out.release();
  cv::Mat gray_l;
  cv::Mat gray_r;
  if (!imageToGray8(left_msg, gray_l) || !imageToGray8(right_msg, gray_r)) {
    return false;
  }
  grayscale_left_8u_out = gray_l;
  grayscale_right_8u_out = gray_r;
  orb_->detectAndCompute(gray_l, cv::noArray(), keypoints_left, descriptors_left);
  orb_->detectAndCompute(gray_r, cv::noArray(), keypoints_right, descriptors_right);
  return !keypoints_left.empty() && !descriptors_left.empty() && !keypoints_right.empty() && !descriptors_right.empty();
}

namespace
{
void resizeToHeight(const cv::Mat & src_bgr, int target_h, cv::Mat & out_bgr)
{
  if (src_bgr.empty()) {
    out_bgr.release();
    return;
  }
  if (src_bgr.rows == target_h) {
    out_bgr = src_bgr;
    return;
  }
  const int w = std::max(1, static_cast<int>(std::lround(
                              static_cast<double>(src_bgr.cols) * static_cast<double>(target_h) /
                              static_cast<double>(src_bgr.rows))));
  cv::resize(src_bgr, out_bgr, cv::Size(w, target_h));
}
}  // namespace

void Feature::enqueueStereoOrbDebugIfRequested(
  bool requested, const std_msgs::msg::Header & header, const cv::Mat & gray_left_8u,
  const std::vector<cv::KeyPoint> & keypoints_left, const cv::Mat & gray_right_8u,
  const std::vector<cv::KeyPoint> & keypoints_right, bool initialized)
{
  if (!requested) {
    return;
  }
  if (gray_left_8u.empty() || gray_left_8u.type() != CV_8UC1 || gray_right_8u.empty() ||
      gray_right_8u.type() != CV_8UC1) {
    return;
  }

  cv::Mat bgr_l;
  cv::Mat bgr_r;
  cv::cvtColor(gray_left_8u, bgr_l, cv::COLOR_GRAY2BGR);
  cv::cvtColor(gray_right_8u, bgr_r, cv::COLOR_GRAY2BGR);
  cv::Mat drawn_l;
  cv::Mat drawn_r;
  cv::drawKeypoints(
    bgr_l, keypoints_left, drawn_l, cv::Scalar(0, 255, 0), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
  cv::drawKeypoints(
    bgr_r, keypoints_right, drawn_r, cv::Scalar(0, 200, 255), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

  cv::putText(
    drawn_l, "LEFT", cv::Point(8, 28), cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
  cv::putText(
    drawn_r, "RIGHT", cv::Point(8, 28), cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);

  const int H = std::max(drawn_l.rows, drawn_r.rows);
  cv::Mat L;
  cv::Mat R;
  resizeToHeight(drawn_l, H, L);
  resizeToHeight(drawn_r, H, R);

  cv::Mat gap(H, 6, CV_8UC3, cv::Scalar(255, 255, 255));
  cv::Mat combined;
  cv::hconcat(L, gap, combined);
  cv::Mat tmp;
  cv::hconcat(combined, R, tmp);
  combined = std::move(tmp);

  const std::string label = "ORB L=" + std::to_string(keypoints_left.size()) + "  R=" +
                            std::to_string(keypoints_right.size()) + "  init_ok=" + (initialized ? "yes" : "no");
  cv::putText(
    combined, label, cv::Point(8, H - 12), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(50, 255, 50), 2, cv::LINE_AA);

  cv_bridge::CvImage viz;
  viz.header = header;
  viz.encoding = sensor_msgs::image_encodings::BGR8;
  viz.image = combined;

  sensor_msgs::msg::Image msg;
  viz.toImageMsg(msg);

  std::lock_guard<std::mutex> lock(orb_debug_mutex_);
  pending_orb_overlay_ = std::move(msg);
}

bool Feature::takeOrbDebugOverlay(sensor_msgs::msg::Image & out)
{
  std::lock_guard<std::mutex> lock(orb_debug_mutex_);
  if (!pending_orb_overlay_.has_value()) {
    return false;
  }
  out = std::move(*pending_orb_overlay_);
  pending_orb_overlay_.reset();
  return true;
}

}  // namespace visual_slam::tracking
