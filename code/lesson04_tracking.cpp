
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
constexpr double kTargetOmega = 2.0 * kPi / kTargetPeriod;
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
constexpr double kHitRateResetPeriod = 2.3;  
constexpr double kInitialPositionVariance = 0.01;
constexpr double kInitialVelocityVariance = 1.0;
constexpr double kInitialCenterVariance = 1.0;
constexpr double kAssociationGate = 0.35;  // 收紧：板间距 0.1~0.3 m，避免换板
constexpr double kAssociationGateGrowth = 0.25;
constexpr double kMaxAssociationGate = 1.0;
constexpr double kImageFallbackRadius = 120.0;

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
                        Eigen::Vector3d& position, double* frontal = nullptr) {
  if (calibration.matrix.empty() || calibration.matrix.rows != 3 ||
      calibration.matrix.cols != 3)
    return false;

  const double width =
      armor.large_armor ? kLargeArmorWidth : kSmallArmorWidth;
  const double half_width = 0.5 * width;
  const double half_height = 0.5 * kArmorHeight;

  const std::vector<cv::Point3f> object_points = {
      // 与检测角点顺序一致：左上、右上、右下、左下（图像 y 向下为正）
      {static_cast<float>(-half_width), static_cast<float>(-half_height), 0.0f},
      {static_cast<float>(half_width), static_cast<float>(-half_height), 0.0f},
      {static_cast<float>(half_width), static_cast<float>(half_height), 0.0f},
      {static_cast<float>(-half_width), static_cast<float>(half_height), 0.0f}};
  const std::vector<cv::Point2f> image_points(armor.corners.begin(),
                                               armor.corners.end());

  cv::Mat rvec;
  cv::Mat tvec;
  bool solved = false;
  try {
    // 平面四点有两个解，按“与上一帧最接近”选，避免解来回翻导致角度跳变。
    std::vector<cv::Mat> rvecs, tvecs;
    const int n = cv::solvePnPGeneric(object_points, image_points,
                                      calibration.matrix, calibration.distortion,
                                      rvecs, tvecs, false, cv::SOLVEPNP_IPPE);
    if (n > 0) {
      static cv::Vec3d last_t(0, 0, 0);
      static bool has_last = false;
      int best = 0;
      double best_d = 1e18;
      for (int i = 0; i < n; ++i) {
        if (tvecs[i].total() < 3) continue;
        const cv::Vec3d t(tvecs[i].at<double>(0), tvecs[i].at<double>(1),
                          tvecs[i].at<double>(2));
        if (t[2] <= 0.0) continue;
        const double d = has_last ? cv::norm(t - last_t) : t[2];
        if (d < best_d) { best_d = d; best = i; }
      }
      if (best_d < 1e18) {
        rvec = rvecs[best];
        tvec = tvecs[best];
        last_t = cv::Vec3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
        has_last = true;
        solved = true;
      }
    }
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
  if (std::getenv("DEBUG_L4") != nullptr) {
    static int sp = 0;
    if (++sp % 20 == 0) {
      std::fprintf(stderr, "[pnp] solved=%d\n", static_cast<int>(solved));
    }
  }
  if (!solved || tvec.total() < 3) return false;

  const double x = tvec.at<double>(0);
  const double y = tvec.at<double>(1);
  const double z = tvec.at<double>(2);
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
      z <= 0.0)
    return false;

  if (frontal != nullptr) {
    cv::Mat Rcv;
    cv::Rodrigues(rvec, Rcv);
    const cv::Vec3d normal(Rcv.at<double>(0, 2), Rcv.at<double>(1, 2),
                           Rcv.at<double>(2, 2));
    const cv::Vec3d ray(x, y, z);
    *frontal = std::abs(normal.dot(ray) / std::max(1e-6, cv::norm(ray)));
    if (std::getenv("RAW_LOG") != nullptr) {
      static int fc = 0;
      if (++fc % 20 == 0) {
        std::fprintf(stderr, "[fr] val=%.3f n=(%.2f,%.2f,%.2f)\n", *frontal,
                     normal[0], normal[1], normal[2]);
      }
    }
  }

  const Eigen::Vector3d camera_xyz_tmp(x, y, z);
  const Eigen::Vector3d position_camera(x, y, z);
  if (std::getenv("RAW_LOG") != nullptr) {
    const Eigen::Matrix3d rot = imu_q.toRotationMatrix();
    const double gyaw = std::atan2(rot(1, 0), rot(0, 0)) * 180.0 / kPi;
    const Eigen::Vector3d gp = Eigen::Vector3d(x, y, z);
    (void)gp;
    std::fprintf(stderr, "[raw] q=(%.6f,%.6f,%.6f,%.6f) t=(%.4f,%.4f,%.4f)\n",
                 imu_q.w(), imu_q.x(), imu_q.y(), imu_q.z(), x, y, z);
  }
  const Eigen::Vector3d position_gimbal =
      calibration.camera_to_gimbal * position_camera +
      calibration.camera_to_gimbal_translation;
  Eigen::Vector3d position_world = imu_q * position_gimbal;

  // 云台转角引起的方位漂移在“进入滤波之前”就修掉，
  // 否则滤波器会把自转学成目标速度（实测速度噪声 0.7 m/s）。
  static const double yaw_err_gain = [] {
    const char* env = std::getenv("TARGET_YAW_ERR_GAIN");
    return env ? std::atof(env) : 0.65;
  }();
  static const double yaw_ref = [] {
    const char* env = std::getenv("TARGET_YAW_REF");
    return env ? std::atof(env) : -90.0;
  }();
  if (yaw_err_gain != 0.0) {
    const Eigen::Matrix3d rot = imu_q.toRotationMatrix();
    const double yaw_now = std::atan2(rot(1, 0), rot(0, 0));
    double dyaw = yaw_now - yaw_ref * kPi / 180.0;
    while (dyaw > M_PI) dyaw -= 2.0 * M_PI;
    while (dyaw < -M_PI) dyaw += 2.0 * M_PI;
    const double ang = -yaw_err_gain * dyaw;
    const double c = std::cos(ang), s_ = std::sin(ang);
    Eigen::Matrix3d rz;
    rz << c, -s_, 0, s_, c, 0, 0, 0, 1;
    position_world = rz * position_world;
  }
  position = position_world;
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
  const double c = std::cos(kTargetOmega * dt);
  const double s = std::sin(kTargetOmega * dt);
  return center + (position - center) * c +
         velocity * (s / kTargetOmega);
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

  const double c = std::cos(kTargetOmega * dt);
  const double s = std::sin(kTargetOmega * dt);
  const double b = s / kTargetOmega;
  const double cc = 1.0 - c;
  const double e = kTargetOmega * s;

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

void syncState(TrackingState& state) {
  state.position = state.filter_state.head<3>();
  state.velocity = state.filter_state.segment<3>(3);
  state.center = state.filter_state.tail<3>();
  state.acceleration =
      -(kTargetOmega * kTargetOmega) * (state.position - state.center);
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
  constexpr int kFilterUpdateStride = 2;  // 每帧都更新：测量更多，输出更平滑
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

  if (std::getenv("DEBUG_L4") != nullptr) {
    static int dbg = 0;
    if (++dbg % 30 == 0) {
      std::fprintf(stderr, "[l4] n=%zu locked=%d vis=%d miss=%d hasm=%d\n", armors.size(),
                   static_cast<int>(state.locked), state.visible_frames, state.missing_frames,
                   static_cast<int>(state.has_measurement));
    }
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
      double fr = 0.0;
      if (!solveArmorPosition(candidate, calibration, imu_q,
                              candidate_position, &fr))
        continue;
      // 侧板（法线与视线夹角大）不参与关联，避免正板/侧板来回切换。
      if (fr < 0.30) continue;
      const double distance = (candidate_position - predicted).norm();
      if (distance < best_distance) {
        best_distance = distance;
        armor = &candidate;
        measured = candidate_position;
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
    double fr0 = 0.0;
    if (!solveArmorPosition(*armor, calibration, imu_q, measured, &fr0) || fr0 < 0.30) {
      updateDebugCenter(state, imu_q, calibration);
      return std::nullopt;
    }
  }

  state.missing_frames = 0;
  state.visible_frames = std::min(state.visible_frames + 1, 5);
  if (state.visible_frames >= 5) state.locked = true;
  state.last_target_center = armorCenter(*armor);
  state.last_target_center_valid = true;

  updateMeasurement(state, measured, timestamp);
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
