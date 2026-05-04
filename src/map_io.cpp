#include "visual_slam/map_io.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>

#include "visual_slam/map/keyframe.hpp"
#include "visual_slam/map/types.hpp"

namespace
{
void writePoseGraphNodes(const std::vector<visual_slam::map::Keyframe> & keyframes, const std::filesystem::path & path)
{
  std::ofstream out(path);
  if (!out) {
    return;
  }
  out << "# pose_graph_nodes: keyframe_id stamp_sec pose_4x4_row_major\n";
  out << std::setprecision(17);
  for (const auto & kf : keyframes) {
    out << kf.id << ' ' << kf.stamp_sec;
    const Eigen::Matrix4d M = kf.pose.matrix();
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        out << ' ' << M(r, c);
      }
    }
    out << '\n';
  }
}

void writePoseGraphEdges(
  const std::vector<visual_slam::map::PoseGraphEdge> & edges, const std::filesystem::path & path)
{
  std::ofstream out(path);
  if (!out) {
    return;
  }
  out << "# pose_graph_edges: from to is_loop relative_pose_4x4_row_major (T_relative)\n";
  out << std::setprecision(17);
  for (const auto & e : edges) {
    const Eigen::Matrix4d M = e.relative_pose.matrix();
    out << e.from << ' ' << e.to << ' ' << (e.is_loop ? 1 : 0);
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        out << ' ' << M(r, c);
      }
    }
    out << '\n';
  }
}

void writeMapPoints(const std::vector<visual_slam::map::MapPoint> & points, const std::filesystem::path & path)
{
  std::ofstream out(path);
  if (!out) {
    return;
  }
  out << "# map_points: id x y z observation_count orb_descriptor_32xuint8...\n";
  out << std::setprecision(17);
  for (const auto & p : points) {
    out << p.id << ' ' << p.position.x() << ' ' << p.position.y() << ' ' << p.position.z() << ' '
        << p.observation_count;
    for (uint8_t b : p.descriptor) {
      out << ' ' << static_cast<unsigned>(b);
    }
    out << '\n';
  }
}
}  // namespace

bool saveGlobalMapSnapshot(
  const visual_slam::map::GlobalMap & map_db, const std::filesystem::path & dir, std::string * error_out)
{
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    if (error_out != nullptr) {
      std::ostringstream oss;
      oss << "create_directories failed: " << ec.message();
      *error_out = oss.str();
    }
    return false;
  }

  const auto nodes_path = dir / "pose_graph_nodes.txt";
  const auto edges_path = dir / "pose_graph_edges.txt";
  const auto points_path = dir / "global_map_points.txt";

  writePoseGraphNodes(map_db.allKeyframes(), nodes_path);
  writePoseGraphEdges(map_db.poseGraphEdges(), edges_path);
  writeMapPoints(map_db.allMapPoints(), points_path);

  if (!std::filesystem::exists(nodes_path) || !std::filesystem::exists(edges_path) ||
      !std::filesystem::exists(points_path)) {
    if (error_out != nullptr) {
      *error_out = "writing map files failed (disk full or permission?)";
    }
    return false;
  }

  {
    std::ofstream readme(dir / "format.txt");
    if (readme) {
      readme << "pose_graph_nodes.txt: keyframe_id, stamp_sec, then 16 doubles (4x4 pose, row-major).\n";
      readme << "pose_graph_edges.txt: from_id, to_id, is_loop (0|1), then 16 doubles (4x4 relative_pose).\n";
      readme << "global_map_points.txt: id, xyz, observation_count, 32 ORB descriptor bytes.\n";
    }
  }

  return true;
}
