#include "visual_slam/core/image_utils.hpp"

#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/image_encodings.hpp>

namespace visual_slam
{

cv::Mat convertImage(const sensor_msgs::msg::Image & msg, const std::string & encoding)
{
  namespace enc = sensor_msgs::image_encodings;
  try
  {
    const auto image = cv_bridge::toCvCopy(msg);
    // Untyped encodings carry no color order; assume OpenCV's.
    if(image->encoding == enc::TYPE_8UC1)
    {
      image->encoding = enc::MONO8;
    }
    else if(image->encoding == enc::TYPE_8UC3)
    {
      image->encoding = enc::BGR8;
    }
    else if(image->encoding == enc::TYPE_8UC4)
    {
      image->encoding = enc::BGRA8;
    }
    return cv_bridge::cvtColor(image, encoding)->image;
  }
  catch(const cv_bridge::Exception &)
  {
    return {};
  }
}

}  // namespace visual_slam
