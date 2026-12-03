
#include "lessons.hpp"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace training {
namespace {


constexpr double kSmallArmorWidth = 0.135;
constexpr double kArmorHeight = 0.125;
constexpr double kLargeArmorWidth = 0.225;


constexpr double kTargetPeriod = 4.0;  
double g_target_period = 4.0;
double targetOmega() { return 2.0 * kPi / std::max(0.5, g_target_period); }
constexpr double kMaxVelocityDt = 0.30;
constexpr double kMaxCoastDt = 0.50;
constexpr double kMaxSpeed = 8.0;
constexpr double kMaxAcceleration = 5.0;
constexpr double kDuplicatePositionEps = 1.0e-5;
constexpr double kDuplicateTime = 0.20;
constexpr double kHarmonicPositionNoise = 5.0e-5;
constexpr double kHarmonicVelocityNoise = 5.0e-3;
constexpr double kHarmonicCenterNoise = 5.0e-6;
constexpr double kMeasurementNoise = 1.5e-3;
constexpr double kHitRateResetPeriod = 1.0e9;  // 关闭每 2.3 s 的滤波重置（会造成周期性跳动）  
constexpr double kInitialPositionVariance = 0.01;
constexpr double kInitialVelocityVariance = 1.0;
constexpr double kInitialCenterVariance = 1.0;
constexpr double kAssociationGate = 0.8;
constexpr double kAssociationGateGrowth = 0.25;
constexpr double kMaxAssociationGate = 2.5;
constexpr double kImageFallbackRadius = 120.0;

Eigen::Vector3d g_last_camera_xyz = Eigen::Vector3d::Zero();
double g_last_world_yaw = 0.0;      // 测量时刻的装甲板世界方位（rad）
double g_last_world_yaw_t = 0.0;    // 对应时间（s）
double g_last_omega = 0.0;          // 目标角速度（rad/s，来自滤波状态）

using FilterState = Eigen::Matrix<double, 9, 1>;
using FilterCovariance = Eigen::Matrix<double, 9, 9>;

cv::Point2f armorCenter(const Armor& armor) {
  cv::Point2f center(0.0f, 0.0f);
  for (const auto& corner : armor.corners) center += corner;
  return center * 0.25f;
}

const Armor* closestArmor(const std::vector<Armor>& armors,
                          const CameraCalibration& calibration) {
  if (armors.empty()) return nullptr;

  const float image_center_x =
      calibration.width > 0 ? 0.5f * calibration.width : 720.0f;
  const float image_center_y =
      calibration.height > 0 ? 0.5f * calibration.height : 540.0f;
  const cv::Point2f image_center(image_center_x, image_center_y);

  const Armor* best = &armors.front();
  float best_distance =
      cv::norm(armorCenter(*best) - image_center);
  for (const auto& armor : armors) {
    const float distance =
        cv::norm(armorCenter(armor) - image_center);
    if (distance < best_distance) {
      best_distance = distance;
      best = &armor;
    }
  }
  return best;
}

double secondsBetween(TimePoint begin, TimePoint end) {
  return std::chrono::duration<double>(end - begin).count();
}

bool solveArmorPosition(const Armor& armor,
                        const CameraCalibration& calibration,
                        const Eigen::Quaterniond& imu_q,
                        Eigen::Vector3d& position) {
  if (calibration.matrix.empty() || calibration.matrix.rows != 3 ||
      calibration.matrix.cols != 3)
    return false;

  const double width =
      armor.large_armor ? kLargeArmorWidth : kSmallArmorWidth;
  const double half_width = 0.5 * width;
  const double half_height = 0.5 * kArmorHeight;

  const std::vector<cv::Point3f> object_points = {
      {static_cast<float>(-half_width), static_cast<float>(half_height),
       0.0f},
      {static_cast<float>(half_width), static_cast<float>(half_height),
       0.0f},
      {static_cast<float>(half_width), static_cast<float>(-half_height),
       0.0f},
      {static_cast<float>(-half_width), static_cast<float>(-half_height),
       0.0f}};
  const std::vector<cv::Point2f> image_points(armor.corners.begin(),
                                               armor.corners.end());

  cv::Mat rvec;
  cv::Mat tvec;
  bool solved = false;
  try {
    solved = cv::solvePnP(object_points, image_points,
                          calibration.matrix, calibration.distortion,
                          rvec, tvec, false, cv::SOLVEPNP_IPPE);
  } catch (const cv::Exception&) {
    solved = false;
  }
  if (!solved || tvec.total() < 3 || tvec.at<double>(2) <= 0.0) {
    try {
      solved = cv::solvePnP(object_points, image_points,
                            calibration.matrix, calibration.distortion,
                            rvec, tvec, false,
                            cv::SOLVEPNP_ITERATIVE);
    } catch (const cv::Exception&) {
      return false;
    }
  }
  if (!solved || tvec.total() < 3) return false;

  const double x = tvec.at<double>(0);
  const double y = tvec.at<double>(1);
  const double z = tvec.at<double>(2);
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
      z <= 0.0)
    return false;

  g_last_camera_xyz = Eigen::Vector3d(x, y, z);
  const Eigen::Vector3d position_camera(x, y, z);
  const Eigen::Vector3d position_gimbal =
      calibration.camera_to_gimbal * position_camera +
      calibration.camera_to_gimbal_translation;
  position = imu_q * position_gimbal;
  return position.allFinite();
}

void clampVelocity(FilterState& filter_state) {
  const Eigen::Vector3d velocity = filter_state.segment<3>(3);
  if (velocity.norm() > kMaxSpeed)
    filter_state.segment<3>(3) = velocity.normalized() * kMaxSpeed;
}

Eigen::Vector3d harmonicPredict(const Eigen::Vector3d& position,
                                const Eigen::Vector3d& velocity,
                                const Eigen::Vector3d& center, double dt) {
  const double c = std::cos(targetOmega() * dt);
  const double s = std::sin(targetOmega() * dt);
  return center + (position - center) * c +
         velocity * (s / targetOmega());
}

void resetFilter(TrackingState& state, const Eigen::Vector3d& position) {
  state.filter_state.setZero();
  state.filter_state.head<3>() = position;
  state.filter_state.tail<3>() = position;

  state.filter_covariance.setZero();
  state.filter_covariance.topLeftCorner<3, 3>() =
      Eigen::Matrix3d::Identity() * kInitialPositionVariance;
  state.filter_covariance.block<3, 3>(3, 3) =
      Eigen::Matrix3d::Identity() * kInitialVelocityVariance;
  state.filter_covariance.bottomRightCorner<3, 3>() =
      Eigen::Matrix3d::Identity() * kInitialCenterVariance;
  state.filter_initialized = true;
}

void predictFilter(TrackingState& state, double dt) {
  if (!state.filter_initialized || !(dt > 0.0)) return;

  const double c = std::cos(targetOmega() * dt);
  const double s = std::sin(targetOmega() * dt);
  const double b = s / targetOmega();
  const double cc = 1.0 - c;
  const double e = targetOmega() * s;

  FilterCovariance transition = FilterCovariance::Identity();
  for (int axis = 0; axis < 3; ++axis) {
    transition(axis, axis) = c;
    transition(axis, axis + 3) = b;
    transition(axis, axis + 6) = cc;
    transition(axis + 3, axis) = -e;
    transition(axis + 3, axis + 3) = c;
    transition(axis + 3, axis + 6) = e;
  }
  state.filter_state = transition * state.filter_state;

  FilterCovariance noise = FilterCovariance::Zero();
  for (int axis = 0; axis < 3; ++axis) {
    noise(axis, axis) = kHarmonicPositionNoise * dt;
    noise(axis + 3, axis + 3) = kHarmonicVelocityNoise * dt;
    noise(axis + 6, axis + 6) = kHarmonicCenterNoise * dt;
  }
  state.filter_covariance =
      transition * state.filter_covariance * transition.transpose() + noise;
  clampVelocity(state.filter_state);
}

void correctFilter(TrackingState& state, const Eigen::Vector3d& measurement) {
  if (!state.filter_initialized) {
    resetFilter(state, measurement);
    return;
  }

  Eigen::Matrix<double, 3, 9> observation =
      Eigen::Matrix<double, 3, 9>::Zero();
  observation.leftCols<3>().setIdentity();
  const Eigen::Matrix3d innovation_covariance =
      observation * state.filter_covariance * observation.transpose() +
      Eigen::Matrix3d::Identity() * kMeasurementNoise;
  const Eigen::Matrix<double, 9, 3> gain =
      state.filter_covariance * observation.transpose() *
      innovation_covariance.inverse();

  state.filter_state +=
      gain * (measurement - state.filter_state.head<3>());
  state.filter_covariance =
      (FilterCovariance::Identity() - gain * observation) *
      state.filter_covariance;
  state.filter_covariance =
      0.5 * (state.filter_covariance + state.filter_covariance.transpose());
  clampVelocity(state.filter_state);
}


// ==== 图像残差更新（结构性改动）====
// 观测用“检测框中心像素”而不是 PnP 的 3D 位置：
//   - 深度不再参与更新（避免 PnP 深度抖动）；
//   - 观测与云台姿态通过 R_imu 显式耦合，而不是隐含在位置里。
void correctFilterImage(TrackingState& state, const cv::Point2f& uv,
                        const Eigen::Quaterniond& imu_q,
                        const CameraCalibration& calibration,
                        double measured_range = -1.0,
                        const Eigen::Vector3d& measured_pos = Eigen::Vector3d::Zero()) {
  const Eigen::Matrix3d Rg = imu_q.toRotationMatrix();
  const Eigen::Matrix3d Rcg = calibration.camera_to_gimbal;
  const Eigen::Vector3d tcg = calibration.camera_to_gimbal_translation;
  const double fx = calibration.matrix.at<double>(0, 0);
  const double fy = calibration.matrix.at<double>(1, 1);
  const double cx0 = calibration.matrix.at<double>(0, 2);
  const double cy0 = calibration.matrix.at<double>(1, 2);

  const Eigen::Vector3d p = state.filter_state.head<3>();
  const Eigen::Vector3d pg = Rg.transpose() * p;
  const Eigen::Vector3d pc = Rcg.transpose() * (pg - tcg);
  if (pc.z() <= 0.1) return;

  const double u_pred = fx * pc.x() / pc.z() + cx0;
  const double v_pred = fy * pc.y() / pc.z() + cy0;
  Eigen::Vector2d residual(uv.x - u_pred, uv.y - v_pred);
  if (std::getenv("IMG_DBG") != nullptr) {
    static int d = 0;
    if (++d % 20 == 0) {
      // 用 PnP 原始位置算一次残差，判断偏差来自“滤波状态”还是“坐标系/外参”
      double du_raw = 0.0, dv_raw = 0.0;
      const Eigen::Vector3d pg_r = Rg.transpose() * measured_pos;
      const Eigen::Vector3d pc_r = Rcg.transpose() * (pg_r - tcg);
      if (pc_r.z() > 0.1) {
        du_raw = uv.x - (fx * pc_r.x() / pc_r.z() + cx0);
        dv_raw = uv.y - (fy * pc_r.y() / pc_r.z() + cy0);
      }
      std::fprintf(stderr, "[imgres] du_state=%.1f du_raw=%.1f dv_raw=%.1f z=%.2f\n",
                   residual.x(), du_raw, dv_raw, pc.z());
    }
  }

  // 雅可比（2x3 位置部分）
  Eigen::Matrix<double, 2, 3> A;
  A << fx / pc.z(), 0.0, -fx * pc.x() / (pc.z() * pc.z()),
       0.0, fy / pc.z(), -fy * pc.y() / (pc.z() * pc.z());
  const Eigen::Matrix<double, 2, 3> J2 = A * Rcg.transpose() * Rg.transpose();

  Eigen::Matrix<double, 2, 9> H = Eigen::Matrix<double, 2, 9>::Zero();
  H.block<2, 3>(0, 0) = J2;

  const double r_pix = 1.5;  // 像素噪声（检测框中心抖动约 1~2 px）
  const Eigen::Matrix2d Rm = Eigen::Matrix2d::Identity() * (r_pix * r_pix);
  const Eigen::Matrix2d S = H * state.filter_covariance * H.transpose() + Rm;

  // 简单门控：残差过大视为坏匹配
  const double mahal = residual.transpose() * S.inverse() * residual;
  static const double gate = [] {
    const char* e = std::getenv("IMG_GATE");
    return e ? std::atof(e) : 25.0;
  }();
  if (!std::isfinite(mahal) || mahal > gate) return;

  const Eigen::Matrix<double, 9, 2> K =
      state.filter_covariance * H.transpose() * S.inverse();
  state.filter_state += K * residual;
  state.filter_covariance =
      (FilterCovariance::Identity() - K * H) * state.filter_covariance;
  state.filter_covariance =
      0.5 * (state.filter_covariance + state.filter_covariance.transpose());

  // 弱距离约束：图像观测只能约束方位，深度不可观测会漂移，
  // 因此把 PnP 距离作为低权重（噪声 0.2 m）的一维更新来稳住深度。
  if (measured_range > 0.3) {
    const Eigen::Vector3d p_mod = state.filter_state.head<3>();
    const double r_mod = std::max(0.3, p_mod.norm());
    Eigen::Matrix<double, 1, 9> Hr = Eigen::Matrix<double, 1, 9>::Zero();
    Hr.block<1, 3>(0, 0) = (p_mod / r_mod).transpose();
    static const double r_noise = [] {
      const char* e = std::getenv("IMG_RNOISE");
      return e ? std::atof(e) : 0.2;
    }();
    const double S_r = (Hr * state.filter_covariance * Hr.transpose())(0, 0) +
                       r_noise * r_noise;
    const Eigen::Matrix<double, 9, 1> Kr =
        state.filter_covariance * Hr.transpose() / S_r;
    state.filter_state += Kr * (measured_range - r_mod);
    state.filter_covariance =
        (FilterCovariance::Identity() - Kr * Hr) * state.filter_covariance;
    state.filter_covariance =
        0.5 * (state.filter_covariance + state.filter_covariance.transpose());
  }
  clampVelocity(state.filter_state);
}

void syncState(TrackingState& state) {
  state.position = state.filter_state.head<3>();
  state.velocity = state.filter_state.segment<3>(3);
  state.center = state.filter_state.tail<3>();
  state.acceleration =
      -(targetOmega() * targetOmega()) * (state.position - state.center);
  if (state.acceleration.norm() > kMaxAcceleration)
    state.acceleration =
        state.acceleration.normalized() * kMaxAcceleration;
}

void updateMeasurement(TrackingState& state,
                       const Eigen::Vector3d& position,
                       TimePoint timestamp) {
  if (!state.has_measurement || !state.filter_initialized) {
    resetFilter(state, position);
    syncState(state);
    state.last_measurement = position;
    state.last_measurement_time = timestamp;
    state.last_update_time = timestamp;
    state.has_measurement = true;
    return;
  }

  const double measurement_dt =
      secondsBetween(state.last_measurement_time, timestamp);

  
  
  if ((position - state.last_measurement).norm() <
          kDuplicatePositionEps &&
      measurement_dt < kDuplicateTime) {
    const double prediction_dt =
        secondsBetween(state.last_update_time, timestamp);
    if (prediction_dt > 1.0e-4 && prediction_dt <= kMaxVelocityDt) {
      predictFilter(state, prediction_dt);
      syncState(state);
    }
    state.last_update_time = timestamp;
    return;
  }

  const double dt = secondsBetween(state.last_update_time, timestamp);
  if (dt > 1.0e-4 && dt <= kMaxVelocityDt) {
    predictFilter(state, dt);
    correctFilter(state, position);
  } else if (dt > kMaxVelocityDt) {
    resetFilter(state, position);
  } else {
    correctFilter(state, position);
  }
  syncState(state);

  state.last_measurement = position;
  state.last_measurement_time = timestamp;
  state.last_update_time = timestamp;
}

void coast(TrackingState& state, TimePoint timestamp) {
  const double dt = secondsBetween(state.last_update_time, timestamp);
  if (dt > 1.0e-4 && dt <= kMaxCoastDt) {
    if (state.filter_initialized) {
      predictFilter(state, dt);
      syncState(state);
    } else {
      state.position += state.velocity * dt;
    }
  }
  state.last_update_time = timestamp;
}

bool projectToImage(const Eigen::Vector3d& position_imu,
                    const Eigen::Quaterniond& imu_q,
                    const CameraCalibration& calibration,
                    cv::Point2f& center) {
  if (calibration.matrix.empty()) return false;

  const Eigen::Vector3d position_gimbal = imu_q.inverse() * position_imu;
  const Eigen::Vector3d position_camera =
      calibration.camera_to_gimbal.transpose() *
      (position_gimbal - calibration.camera_to_gimbal_translation);
  if (position_camera.z() <= 0.0) return false;

  const std::vector<cv::Point3f> object_points = {
      {static_cast<float>(position_camera.x()),
       static_cast<float>(position_camera.y()),
       static_cast<float>(position_camera.z())}};
  const cv::Mat rvec = cv::Mat::zeros(3, 1, CV_64F);
  const cv::Mat tvec = cv::Mat::zeros(3, 1, CV_64F);
  std::vector<cv::Point2f> image_points;
  try {
    cv::projectPoints(object_points, rvec, tvec, calibration.matrix,
                      calibration.distortion, image_points);
  } catch (const cv::Exception&) {
    return false;
  }
  if (image_points.size() != 1 ||
      !std::isfinite(image_points[0].x) ||
      !std::isfinite(image_points[0].y))
    return false;
  center = image_points[0];
  return true;
}

void updateDebugCenter(TrackingState& state,
                       const Eigen::Quaterniond& imu_q,
                       const CameraCalibration& calibration) {
  if (!state.has_measurement) {
    state.debug_center_valid = false;
    return;
  }
  cv::Point2f center;
  if (projectToImage(state.position, imu_q, calibration, center)) {
    state.debug_center = center;
    state.debug_center_valid = true;
  } else {
    state.debug_center_valid = false;
  }
}

}  
Eigen::Vector3d lastCameraXyz() { return g_last_camera_xyz; }

double lastMeasuredWorldYaw() { return g_last_world_yaw; }
double lastMeasuredWorldYawTime() { return g_last_world_yaw_t; }
double lastTargetOmega() { return g_last_omega; }

void setTargetPeriod(double period_sec) {
  if (period_sec > 0.8 && period_sec < 12.0) g_target_period = period_sec;
}

double targetPeriod() { return g_target_period; }

std::optional<Target> lesson04_tracking(
    const std::vector<Armor>& armors, TimePoint timestamp,
    const Eigen::Quaterniond& imu_q,
    const CameraCalibration& calibration, TrackingState& state) {
  
  if (armors.empty()) {
    state.visible_frames = 0;
    if (!state.locked) {
      state.missing_frames = 0;
      state.has_measurement = false;
      state.velocity.setZero();
      state.filter_initialized = false;
      state.last_target_center_valid = false;
      state.debug_center_valid = false;
      return std::nullopt;
    }

    state.missing_frames = std::min(state.missing_frames + 1, 15);
    if (state.missing_frames >= 15) {
      state.locked = false;
      state.missing_frames = 0;
      state.has_measurement = false;
      state.velocity.setZero();
      state.filter_initialized = false;
      state.last_target_center_valid = false;
      state.debug_center_valid = false;
      return std::nullopt;
    }
    if (!state.has_measurement) {
      state.debug_center_valid = false;
      return std::nullopt;
    }

    coast(state, timestamp);
    updateDebugCenter(state, imu_q, calibration);
    Target target;
    target.position = state.position;
    target.velocity = state.velocity;
    target.acceleration = state.acceleration;
    return target;
  }

  
  static TimePoint last_hit_rate_reset{};
  static bool hit_rate_reset_initialized = false;
  if (!hit_rate_reset_initialized) {
    last_hit_rate_reset = timestamp;
    hit_rate_reset_initialized = true;
  }
  if (state.locked && state.has_measurement &&
      secondsBetween(last_hit_rate_reset, timestamp) >=
          kHitRateResetPeriod) {
    state.has_measurement = false;
    state.filter_initialized = false;
    state.velocity.setZero();
    state.acceleration.setZero();
    state.center = state.position;
    last_hit_rate_reset = timestamp;
  }

  
  static int filter_frame_counter = 0;
  ++filter_frame_counter;
  constexpr int kFilterUpdateStride = 1;  // 每帧更新，减少 coast 预测带来的抖动
  if (state.locked &&
      filter_frame_counter % kFilterUpdateStride != 0) {
    coast(state, timestamp);
    updateDebugCenter(state, imu_q, calibration);
    Target target;
    target.position = state.position;
    target.velocity = state.velocity;
    target.acceleration = state.acceleration;
    return target;
  }

  const bool tracking =
      state.has_measurement && state.filter_initialized;

  const Armor* armor = nullptr;
  Eigen::Vector3d measured = Eigen::Vector3d::Zero();

  if (tracking) {
    double dt = secondsBetween(state.last_update_time, timestamp);
    dt = std::clamp(dt, 0.0, kMaxCoastDt);
    const Eigen::Vector3d predicted =
        harmonicPredict(state.position, state.velocity, state.center, dt);

    const double gate = std::min(
        kMaxAssociationGate,
        kAssociationGate + kAssociationGateGrowth * state.missing_frames);
    double best_distance = gate;
    for (const auto& candidate : armors) {
      Eigen::Vector3d candidate_position;
      if (!solveArmorPosition(candidate, calibration, imu_q,
                              candidate_position))
        continue;
      // 换板身份：同时参考滤波预测和“上一帧实际接受的原始位置”，
      // 两者取更近的，避免滤波器漂移时把真板排除掉。
      static Eigen::Vector3d last_raw = Eigen::Vector3d::Zero();
      static bool has_last_raw = false;
      const double d_pred = (candidate_position - predicted).norm();
      const double d_raw = has_last_raw
          ? (candidate_position - last_raw).norm() : 1e9;
      const double distance = std::min(d_pred, d_raw);
      if (!has_last_raw) last_raw = candidate_position;
      if (distance < best_distance) {
        best_distance = distance;
        armor = &candidate;
        measured = candidate_position;
        last_raw = candidate_position;
        has_last_raw = true;
      }
    }
    if (armor == nullptr) {
      
      
      cv::Point2f expected_center;
      const bool has_expected =
          projectToImage(predicted, imu_q, calibration, expected_center);
      const Armor* visible = nullptr;
      cv::Point2f visible_center;
      float best_image_distance = kImageFallbackRadius;
      for (const auto& candidate : armors) {
        const cv::Point2f center = armorCenter(candidate);
        float distance = 1.0e9f;
        if (has_expected) {
          distance = std::min(
              distance, static_cast<float>(cv::norm(center - expected_center)));
        }
        if (state.last_target_center_valid) {
          distance = std::min(
              distance,
              static_cast<float>(
                  cv::norm(center - state.last_target_center)));
        }
        if (distance < best_image_distance) {
          best_image_distance = distance;
          visible = &candidate;
          visible_center = center;
        }
      }

      if (visible != nullptr) {
        state.missing_frames = 0;
        state.last_target_center = visible_center;
        state.last_target_center_valid = true;
        if (!state.locked) return std::nullopt;
        coast(state, timestamp);
        updateDebugCenter(state, imu_q, calibration);
        Target target;
        target.position = state.position;
        target.velocity = state.velocity;
        target.acceleration = state.acceleration;
        return target;
      }

      state.visible_frames = 0;
      state.missing_frames = std::min(state.missing_frames + 1, 15);
      if (state.missing_frames >= 15) {
        state.locked = false;
        state.missing_frames = 0;
        state.has_measurement = false;
        state.velocity.setZero();
        state.filter_initialized = false;
        state.last_target_center_valid = false;
        state.debug_center_valid = false;
        return std::nullopt;
      }
      if (!state.locked) {
        state.has_measurement = false;
        state.filter_initialized = false;
        state.last_target_center_valid = false;
        state.debug_center_valid = false;
        return std::nullopt;
      }
      coast(state, timestamp);
      updateDebugCenter(state, imu_q, calibration);
      Target target;
      target.position = state.position;
      target.velocity = state.velocity;
      target.acceleration = state.acceleration;
      return target;
    }
  } else {
    armor = closestArmor(armors, calibration);
    if (armor == nullptr) return std::nullopt;
    if (!solveArmorPosition(*armor, calibration, imu_q, measured)) {
      updateDebugCenter(state, imu_q, calibration);
      return std::nullopt;
    }
  }

  state.missing_frames = 0;
  state.visible_frames = std::min(state.visible_frames + 1, 5);
  if (state.visible_frames >= 5) state.locked = true;
  state.last_target_center = armorCenter(*armor);
  state.last_target_center_valid = true;

  // 记录“测量时刻”的世界方位与角速度，供直接角度瞄准使用。
  {
    // 注意：measured 已经是“map 朝向、云台原点”下的位置（solveArmorPosition 的返回值），
    // 不能再乘一次 imu_q。
    const Eigen::Vector3d pos_map = measured;
    g_last_world_yaw = std::atan2(pos_map.y(), pos_map.x());
    g_last_world_yaw_t = std::chrono::duration<double>(
        timestamp.time_since_epoch()).count();
    // 角速度由“测量方位的平滑差分”得到：比滤波速度干净得多。
    static double prev_yaw = 0.0, prev_t = 0.0, yaw_smooth = 0.0;
    static bool yaw_init = false;
    const double now_t = g_last_world_yaw_t;
    if (!yaw_init) {
      prev_yaw = g_last_world_yaw;
      yaw_smooth = g_last_world_yaw;
      prev_t = now_t;
      yaw_init = true;
    } else {
      yaw_smooth = 0.8 * yaw_smooth + 0.2 * g_last_world_yaw;
      const double dt_y = now_t - prev_t;
      if (dt_y > 1e-3 && dt_y < 0.2) {
        double d = yaw_smooth - prev_yaw;
        while (d > M_PI) d -= 2.0 * M_PI;
        while (d < -M_PI) d += 2.0 * M_PI;
        g_last_omega = d / dt_y;
      }
      prev_yaw = yaw_smooth;
      prev_t = now_t;
    }
  }

  // ==== 观测选择：图像残差（IMG_UPD）或 PnP 位置 ====
  static const bool img_upd = std::getenv("IMG_UPD") != nullptr;
  if (img_upd && armor != nullptr) {
    if (!state.has_measurement || !state.filter_initialized) {
      updateMeasurement(state, measured, timestamp);  // 首帧用 3D 初始化深度
    } else {
      const double dt = secondsBetween(state.last_update_time, timestamp);
      if (dt > 1e-4 && dt <= kMaxVelocityDt) {
        predictFilter(state, dt);
      } else if (dt > kMaxVelocityDt) {
        updateMeasurement(state, measured, timestamp);
      }
      state.last_update_time = timestamp;
      correctFilterImage(state, armorCenter(*armor), imu_q, calibration, measured.norm(), measured);
      syncState(state);
      state.has_measurement = true;
      state.last_measurement = measured;
      state.last_measurement_time = timestamp;
    }
  } else {
    updateMeasurement(state, measured, timestamp);
  }
  updateDebugCenter(state, imu_q, calibration);
  if (!state.locked) return std::nullopt;

  Target target;
  target.position = state.position;
  target.velocity = state.velocity;
  target.acceleration = state.acceleration;
  return target;
}


std::optional<cv::Point2f> lesson04_project_target(
    const Target& target, const CameraCalibration& calibration,
    const Eigen::Quaterniond& imu_q) {
  cv::Point2f center;
  if (!projectToImage(target.position, imu_q, calibration, center))
    return std::nullopt;
  return center;
}
}  
