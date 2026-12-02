#pragma once
#include <Eigen/Geometry>
#include <optional>
#include <opencv2/core.hpp>

namespace training {
// 仅第四讲使用；由学员设计跨帧状态，其余讲不接收它。
//
// 基础跟踪的状态：上一帧的观测（世界系位置、时间、像素中心）与差分得到的
// 速度估计。帧间丢失时保留上一帧位置，超过 kMaxTrackGap 秒未更新则失效。
struct TrackingState {
  bool valid = false;
  // 常加速度模型的三轴状态：位置/速度/加速度，每个轴一个 3x3 协方差。
  Eigen::Vector3d position = Eigen::Vector3d::Zero();      // m，世界系
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();      // m/s
  Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();  // m/s²
  Eigen::Matrix3d covariance[3] = {
      Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity()};
  double last_time_sec = 0.0;
  double last_distance = 0.0;
  Eigen::Vector3d last_camera_xyz = Eigen::Vector3d::Zero();

  // ==== 谐波模型（沿用同学方案）====
  // 9 维状态：[位置(3), 速度(3), 旋转中心(3)]
  Eigen::Matrix<double, 9, 1> filter_state = Eigen::Matrix<double, 9, 1>::Zero();
  Eigen::Matrix<double, 9, 9> filter_covariance = Eigen::Matrix<double, 9, 9>::Identity();
  bool filter_initialized = false;
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  bool locked = false;
  int missing_frames = 0;
  int visible_frames = 0;
  bool has_measurement = false;
  Eigen::Vector3d last_measurement = Eigen::Vector3d::Zero();
  TimePoint last_measurement_time{};
  TimePoint last_update_time{};
  cv::Point2f last_target_center{0.0f, 0.0f};
  bool last_target_center_valid = false;
  cv::Point2f debug_center{0.0f, 0.0f};
  bool debug_center_valid = false;
};
}  // namespace training
