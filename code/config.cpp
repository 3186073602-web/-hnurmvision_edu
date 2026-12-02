#include "config.hpp"
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace training {
namespace {
template <std::size_t N>
void read_array(const YAML::Node& root, const char* name,
                std::array<double, N>& output) {
  const auto node = root[name];
  if (!node || !node.IsSequence() || node.size() != N)
    throw std::runtime_error(std::string("配置项 ") + name + " 必须包含 " +
                             std::to_string(N) + " 个数");
  for (std::size_t i = 0; i < N; ++i) output[i] = node[i].as<double>();
  if (!std::all_of(output.begin(), output.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::runtime_error(std::string("配置项 ") + name + " 含非有限数值");
}
}

Config load_config(const std::string& path) {
  const auto y = YAML::LoadFile(path);
  Config c;
  if (y["display"]) c.display = y["display"].as<bool>();
  if (y["allow_fire"]) c.allow_fire = y["allow_fire"].as<bool>();
  if (y["enable_rune"]) c.enable_rune = y["enable_rune"].as<bool>();
  if (y["show_prediction"]) c.show_prediction = y["show_prediction"].as<bool>();
  if (y["show_diagnostics"]) c.show_diagnostics = y["show_diagnostics"].as<bool>();
  if (y["pose_only"]) c.pose_only = y["pose_only"].as<bool>();
  if (y["detect_only"]) c.detect_only = y["detect_only"].as<bool>();
  if (y["target_yaw_err_gain"]) c.target_yaw_err_gain = y["target_yaw_err_gain"].as<double>();
  if (y["pnp_yaw_trim_deg"]) c.pnp_yaw_trim_deg = y["pnp_yaw_trim_deg"].as<double>();
  if (y["bore_offset_px"]) c.bore_offset_px = y["bore_offset_px"].as<double>();
  if (y["aim_yaw_trim_deg"]) c.aim_yaw_trim_deg = y["aim_yaw_trim_deg"].as<double>();
  if (y["target_yaw_ref_deg"]) c.target_yaw_ref_deg = y["target_yaw_ref_deg"].as<double>();
  if (y["min_armor_confidence"]) c.min_armor_confidence = y["min_armor_confidence"].as<double>();
  if (y["keep_best_armor"]) c.keep_best_armor = y["keep_best_armor"].as<bool>();
  if (y["aim_servo"]) c.aim_servo = y["aim_servo"].as<bool>();
  if (y["servo_gain"]) c.servo_gain = y["servo_gain"].as<double>();
  if (y["servo_pitch_bias_deg"]) c.servo_pitch_bias_deg = y["servo_pitch_bias_deg"].as<double>();
  if (y["search_on_loss"]) c.search_on_loss = y["search_on_loss"].as<bool>();
  if (y["aim_pitch_trim_deg"]) c.aim_pitch_trim_deg = y["aim_pitch_trim_deg"].as<double>();
  if (y["calib_sweep"]) c.calib_sweep = y["calib_sweep"].as<bool>();
  if (y["static_fixed_aim"]) c.static_fixed_aim = y["static_fixed_aim"].as<bool>();
  if (y["static_yaw_deg"]) c.static_yaw_deg = y["static_yaw_deg"].as<double>();
  if (y["static_pitch_deg"]) c.static_pitch_deg = y["static_pitch_deg"].as<double>();
  read_array(y, "camera_matrix", c.camera_matrix);
  read_array(y, "distort_coeffs", c.distort_coeffs);
  read_array(y, "R_camera2gimbal", c.camera_to_gimbal);
  read_array(y, "t_camera2gimbal", c.camera_to_gimbal_translation);
  if (c.camera_matrix[0] <= 0 || c.camera_matrix[4] <= 0 ||
      std::abs(c.camera_matrix[8] - 1.0) > 1e-9)
    throw std::runtime_error("无效的仿真 IO 配置");
  return c;
}
}

namespace training {
CameraCalibration load_calibration(const Config& config) {
  CameraCalibration calibration;
  calibration.matrix = cv::Mat(config.camera_matrix).reshape(1, 3).clone();
  calibration.distortion = cv::Mat(config.distort_coeffs).reshape(1, 1).clone();
  calibration.camera_to_gimbal = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
      config.camera_to_gimbal.data());
  calibration.camera_to_gimbal_translation = Eigen::Map<const Eigen::Vector3d>(
      config.camera_to_gimbal_translation.data());
  calibration.width = 1440;
  calibration.height = 1080;
  return calibration;
}
}
