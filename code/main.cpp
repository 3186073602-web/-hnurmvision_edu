#include "lessons.hpp"
#include "io_context.hpp"
#include "vision_gt.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <deque>
#include <optional>
#include <csignal>
#include <algorithm>
#include <cstdio>
#include <string>

namespace {
volatile std::sig_atomic_t interrupted = 0;
void on_signal(int) { interrupted = 1; }

// 把第三讲的检测结果画到显示画面上。检测本身在 lesson03_detection 里完成，
// 这里只负责可视化：角点顺序为左上、右上、右下、左下，与 types.hpp 的约定一致。
// 把世界系（IMU 稳定系）下的点投影回图像：世界→云台→相机→像素。
std::optional<cv::Point2f> projectWorld(const Eigen::Vector3d& world,
                                        const Eigen::Quaterniond& imu_q,
                                        const Eigen::Vector3d& origin,
                                        const training::CameraCalibration& calibration) {
  if (!calibration.valid()) return std::nullopt;
  const Eigen::Vector3d gimbal = imu_q.inverse() * (world - origin);
  const Eigen::Vector3d camera =
      calibration.camera_to_gimbal.transpose() * (gimbal - calibration.camera_to_gimbal_translation);
  if (camera.z() <= 1e-3) return std::nullopt;
  const double fx = calibration.matrix.at<double>(0, 0);
  const double fy = calibration.matrix.at<double>(1, 1);
  const double cx = calibration.matrix.at<double>(0, 2);
  const double cy = calibration.matrix.at<double>(1, 2);
  return cv::Point2f(static_cast<float>(fx * camera.x() / camera.z() + cx),
                     static_cast<float>(fy * camera.y() / camera.z() + cy));
}

void drawRune(cv::Mat& frame, const training::Rune& rune) {
  cv::Point polygon[4];
  for (int i = 0; i < 4; ++i) {
    polygon[i] = cv::Point(cvRound(rune.corners[i].x), cvRound(rune.corners[i].y));
  }
  for (int i = 0; i < 4; ++i) {
    cv::line(frame, polygon[i], polygon[(i + 1) % 4], cv::Scalar(0, 235, 255), 2, cv::LINE_AA);
  }
  char label[48];
  std::snprintf(label, sizeof(label), "RUNE %.2f", rune.confidence);
  cv::putText(frame, label, cv::Point(polygon[0].x, std::max(14, polygon[0].y - 6)),
              cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 235, 255), 1, cv::LINE_AA);
}

void drawArmors(cv::Mat& frame, const std::vector<training::Armor>& armors) {
  // 只影响显示：检测角点是灯条外沿（P nP 用的物理尺寸），画框时外扩到整块板。
  constexpr float kWiden = 1.35F;
  constexpr float kTall = 2.05F;
  for (const auto& armor : armors) {
    cv::Point2f center(0, 0);
    for (const auto& corner : armor.corners) center += corner;
    center *= 0.25F;

    // corners 是 Point2f，必须逐个取整，不能把 float 直接按 int 重解释。
    cv::Point polygon[4];
    for (int i = 0; i < 4; ++i) {
      const cv::Point2f p(center.x + (armor.corners[i].x - center.x) * kWiden,
                          center.y + (armor.corners[i].y - center.y) * kTall);
      polygon[i] = cv::Point(cvRound(p.x), cvRound(p.y));
    }

    // 大小板用不同颜色区分：绿色 = 小装甲板，橙色 = 大装甲板（哨兵）。
    const cv::Scalar color = armor.large_armor ? cv::Scalar(0, 165, 255)
                                               : cv::Scalar(0, 255, 0);
    for (int i = 0; i < 4; ++i) {
      cv::line(frame, polygon[i], polygon[(i + 1) % 4], color, 2, cv::LINE_AA);
    }

    // 每个角点单独标出来，方便检查角点顺序是否正确。
    for (int i = 0; i < 4; ++i) {
      cv::circle(frame, polygon[i], 3, cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
    }

    char label[64];
    std::snprintf(label, sizeof(label), "%s %.2f",
                  armor.large_armor ? "LARGE" : "SMALL", armor.confidence);

    const cv::Point text_anchor{polygon[0].x, std::max(0, polygon[0].y - 8)};
    int baseline = 0;
    const cv::Size text_size =
        cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);
    cv::rectangle(frame,
                  cv::Rect(text_anchor.x, text_anchor.y - text_size.height - 6,
                           text_size.width + 8, text_size.height + 10),
                  cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(frame, label,
                cv::Point(text_anchor.x + 4, text_anchor.y - 4),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv::LINE_AA);
  }

  if (armors.empty()) {
    cv::putText(frame, "NO ARMOR", cv::Point(30, 50),
                cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 0, 255), 2,
                cv::LINE_AA);
  }
}
}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  const auto config = training::load_config(argc > 1 ? argv[1] : "configs/simulation.yaml");
  const auto calibration = training::load_calibration(config);
  training::io::IoContext devices{config};
  training::TrackingState tracking;
  devices.open();

  // 可选：第二个参数是录制文件路径。直接写显示画面，避免窗口被遮挡/缩放
  // 影响录屏质量；30fps、原始分辨率。
  cv::VideoWriter recorder;
  const bool recording = argc > 2;
  if (recording) {
    recorder.open(argv[2], cv::VideoWriter::fourcc('m', 'p', '4', 'v'), 30.0,
                 cv::Size(1440, 1080));
    if (!recorder.isOpened()) {
      std::fprintf(stderr, "cannot open video file %s\n", argv[2]);
      return 1;
    }
  }

  if (config.display) {
    cv::namedWindow("RoboMaster training", cv::WINDOW_AUTOSIZE);
  }
  bool display_configured = false;

  while (!interrupted) {
    auto input = devices.read();
    training::Command command{};
    static Eigen::Vector3d aim_point_draw = Eigen::Vector3d::Zero();
    static bool has_aim_point = false;
    static cv::Point2f aim_px_draw(0.0F, 0.0F);
    static bool has_aim_px = false;
    if (input) {
      const auto armors = training::lesson03_detection(input->image);
      const auto runes = training::lesson03_rune_detection(input->image);
      if (devices.config.display) {
        drawArmors(input->image, armors);
        for (const auto& rune : runes) drawRune(input->image, rune);
      }
      auto target = training::lesson04_tracking(
          armors, input->timestamp, input->imu_q, calibration, tracking);
      // 目标方位随云台 yaw 的漂移修正（实测 POS 误差与云台转角成正比）。
      std::optional<training::Target> corrected;
      if (target && devices.config.target_yaw_err_gain != 0.0) {
        const Eigen::Matrix3d rot = input->imu_q.toRotationMatrix();
        const double yaw_now = std::atan2(rot(1, 0), rot(0, 0));
        const double yaw_ref = devices.config.target_yaw_ref_deg * training::kPi / 180.0;
        double dyaw = yaw_now - yaw_ref;
        while (dyaw > M_PI) dyaw -= 2 * M_PI;
        while (dyaw < -M_PI) dyaw += 2 * M_PI;
        const double angle = -devices.config.target_yaw_err_gain * dyaw;
        Eigen::Matrix3d rz;
        rz << std::cos(angle), -std::sin(angle), 0,
              std::sin(angle),  std::cos(angle), 0,
              0, 0, 1;
        training::Target t = *target;
        t.position = rz * target->position;
        t.velocity = rz * target->velocity;
        corrected = t;
      }
      if (corrected) target = corrected;

      if (devices.config.detect_only) {
        // 只检测：不向云台发任何指令，云台保持不动，只画目标框。
        command = training::Command{};
      } else if (std::getenv("CALIB_SWEEP") != nullptr) {
        static double phase = 0.0;
        phase += 0.02;
        command.control = true;
        command.shoot = false;
        command.yaw = -training::kPi * 0.5 + 0.14 * std::sin(phase * 0.9);   // ±8°
        command.pitch = 25.0 * training::kPi / 180.0 + 0.09 * std::sin(phase * 0.6);  // ±5°
      } else if (devices.config.static_fixed_aim) {
        // 固定角：不算任何东西，直接发配置里的 yaw/pitch（静止靶保底）。
        command.control = true;
        command.yaw = devices.config.static_yaw_deg * training::kPi / 180.0;
        command.pitch = devices.config.static_pitch_deg * training::kPi / 180.0;
        command.shoot = devices.config.allow_fire;
      } else if (target) {
        // 谐波预测 + 直接绝对角：不再用图像伺服，避免走走停停。
        const double dt1_aim =
            std::chrono::duration<double>(training::Clock::now() - input->timestamp).count();
        const double dist_aim = std::max(0.3, target->position.norm());
        const double tf_aim = dist_aim / std::max(1.0, input->bullet_speed);
        const double lead_aim = std::clamp(dt1_aim + tf_aim, 0.02, 0.6);
        static const double period = [] {
          const char* env = std::getenv("TARGET_PERIOD");
          return env ? std::atof(env) : 4.0;
        }();
        const double w = 2.0 * training::kPi / std::max(0.5, period);
        const Eigen::Vector3d p = target->position;
        const Eigen::Vector3d vel = target->velocity;
        const Eigen::Vector3d acc = target->acceleration;
        Eigen::Vector3d predicted;
        if (vel.norm() > 0.3) {
          const Eigen::Vector3d center = p + acc / (w * w);
          predicted = center + (p - center) * std::cos(w * lead_aim) +
                      vel * (std::sin(w * lead_aim) / w);
        } else {
          predicted = p + vel * lead_aim + 0.5 * acc * lead_aim * lead_aim;
        }
        // 预测位移限幅：避免滤波启动瞬间的异常值把云台甩走。
        Eigen::Vector3d pred_off = predicted - p;
        if (pred_off.norm() > 0.30) pred_off *= 0.30 / pred_off.norm();
        predicted = p + pred_off;
        training::Target aim_target = *target;
        aim_target.position = predicted;
        aim_target.velocity.setZero();
        aim_target.acceleration.setZero();
        aim_point_draw = predicted;
        has_aim_point = true;
        has_aim_px = false;
        const auto solved =
            training::lesson05_aiming(aim_target, input->timestamp, input->bullet_speed);
        command = solved;
        if (command.control && devices.config.allow_fire) command.shoot = true;
      } else {
        // 丢失目标：慢速左右扫描搜索，避免云台停在看不到靶的位置。
        static double search_phase = 0.0;
        search_phase += 0.015;
        command.control = true;
        command.shoot = false;
        command.yaw = -training::kPi * 0.5 + 0.35 * std::sin(search_phase);  // ±20°
        command.pitch = 27.0 * training::kPi / 180.0;
      }

      if (std::getenv("CALIB_LOG") != nullptr && target && !armors.empty()) {
        const Eigen::Quaterniond& q = input->imu_q;
        std::fprintf(stderr,
                     "[calib] t=(%.4f,%.4f,%.4f) q=(%.6f,%.6f,%.6f,%.6f) gim=(%.4f,%.4f,%.4f)\n",
                     tracking.last_camera_xyz.x(), tracking.last_camera_xyz.y(),
                     tracking.last_camera_xyz.z(), q.w(), q.x(), q.y(), q.z(),
                     input->gimbal_origin.x(), input->gimbal_origin.y(),
                     input->gimbal_origin.z());
      }

      if (std::getenv("CMD_LOG") != nullptr) {
        static int cmd_log = 0;
        if (++cmd_log % 5 == 0) {
          std::fprintf(stderr, "[cmd] %.2f %.2f\n",
                       command.yaw * 180.0 / training::kPi,
                       command.pitch * 180.0 / training::kPi);
        }
      }
      if (std::getenv("POS_LOG") != nullptr && target) {
        static int pos_log = 0;
        if (++pos_log % 5 == 0) {
          std::fprintf(stderr, "[pos] %.4f %.4f %.4f\n",
                       target->position.x(), target->position.y(), target->position.z());
        }
      }

      if (std::getenv("AIM_LOG") != nullptr) {
        static int aim_log = 0;
        if (++aim_log % 30 == 0) {
          std::fprintf(stderr, "[aimlog] cmd_yaw=%.1f cmd_pitch=%.1f ctrl=%d shoot=%d pos=(%.2f,%.2f,%.2f)\n",
                       command.yaw * 180.0 / training::kPi,
                       command.pitch * 180.0 / training::kPi,
                       (int)command.control, (int)command.shoot,
                       target ? target->position.x() : 0.0,
                       target ? target->position.y() : 0.0,
                       target ? target->position.z() : 0.0);
        }
      }

      // 第四讲可视化：PnP 位姿 vs 仿真真值；预测 250ms 后的位置并统计误差。
      static std::deque<std::pair<double, Eigen::Vector3d>> predictions;
      static double last_lead = 0.25;
      static double last_pred_error = 0.0;
      static bool has_pred_error = false;
      static double last_pose_error = 0.0;
      static bool has_pose_error = false;
      const double now_sec =
          std::chrono::duration<double>(input->timestamp.time_since_epoch()).count();
      // 预测时间 = 真实所需的提前时间：处理延迟 dt1 + 发弹延时 delay + 飞行时间 t_f。
      // 仿真里 delay = 0；t_f 用距离 / 弹速估算（弹道解算里会再细化）。
      const double dt1_sec =
          std::chrono::duration<double>(training::Clock::now() - input->timestamp).count();
      const double distance_now = target ? target->position.norm() : 0.0;
      const double flight_time =
          input->bullet_speed > 1.0 ? distance_now / input->bullet_speed : 0.0;
      const double kPredictAhead = std::clamp(dt1_sec + flight_time, 0.02, 0.6);

      if (target) {
        // 真值：/tf 中离 PnP 结果最近的装甲板中心（云台系）。
        // 位姿误差只在近似静止时显示：靶车在动时真值关联和框抖动都会放大误差。
        if (target->velocity.norm() < 0.2) {
          if (const auto gt = training::io::nearestArmorInGimbal(target->position)) {
            last_pose_error = (target->position - *gt).norm();
            has_pose_error = true;
          }
        } else {
          has_pose_error = false;
        }

        const Eigen::Vector3d predicted = target->position + target->velocity * kPredictAhead +
                                          0.5 * target->acceleration * kPredictAhead * kPredictAhead;
        // 记录预测时对应的“目标时刻”，到点后再比较误差。
        const double predicted_at_time = now_sec + kPredictAhead;
        predictions.emplace_back(predicted_at_time, predicted);
        last_lead = kPredictAhead;

        // 画 250ms 后的预测框（青色，仅 show_prediction 打开时）。
        // predicted 是相对云台原点的向量，投影前要先加回原点。
        if (devices.config.show_prediction && !armors.empty()) {
          if (const auto predicted_px = projectWorld(
                  predicted + input->gimbal_origin, input->imu_q, input->gimbal_origin,
                  calibration)) {
            const cv::Rect2f box = cv::boundingRect(armors.front().corners);
            const double current_z = target->position.norm();
            const double predicted_z = predicted.norm();
            const float scale = predicted_z > 1e-3
                ? static_cast<float>(current_z / predicted_z) : 1.0F;
            const cv::Size2f size(box.width * scale, box.height * scale);
            const cv::Rect2f rect(predicted_px->x - size.width * 0.5F,
                                  predicted_px->y - size.height * 0.5F,
                                  size.width, size.height);
            cv::rectangle(input->image, rect, cv::Scalar(255, 200, 0), 2, cv::LINE_AA);
            char pred_label[32];
            std::snprintf(pred_label, sizeof(pred_label), "PRED %dms",
                          static_cast<int>(last_lead * 1000.0));
            cv::putText(input->image, pred_label,
                        cv::Point(static_cast<int>(rect.x), static_cast<int>(rect.y) - 6),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 200, 0), 1, cv::LINE_AA);
          }
        }

        // 250ms 后：预测位置与该时刻实际观测到的目标位置比较，误差显示在左下角。
        while (devices.config.show_prediction && !predictions.empty() &&
               now_sec >= predictions.front().first) {
          const Eigen::Vector3d predicted_at = predictions.front().second;
          predictions.pop_front();
          last_pred_error = (predicted_at - target->position).norm();
          has_pred_error = true;
        }
      }

      if (devices.config.display) {
        char line[128];
        // 瞄准点（红十字）：程序真正送到弹道解算的那个点。
        if (has_aim_px) {
          // 红色十字 = 枪口轴线（画面中心）；装甲板偏离中心多少，就是当前的提前量。
          const int ax = static_cast<int>(devices.config.camera_matrix[2]);
          const int ay = static_cast<int>(devices.config.camera_matrix[5]);
          cv::drawMarker(input->image, cv::Point(ax, ay), cv::Scalar(0, 0, 255),
                         cv::MARKER_CROSS, 28, 2, cv::LINE_AA);
          cv::putText(input->image, "AXIS", cv::Point(ax + 18, ay - 12),
                      cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
          // 黄色小圈 = 伺服设定点（含提前量），板应收敛到这里。
          cv::circle(input->image,
                     cv::Point(static_cast<int>(aim_px_draw.x), static_cast<int>(aim_px_draw.y)),
                     6, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
        }
        // 下发给下位机的指令（yaw/pitch 角度、是否开火）。
        {
          char cmd_line[160];
          std::snprintf(cmd_line, sizeof(cmd_line), "CMD yaw=%.1f pitch=%.1f %s%s",
                        command.yaw * 180.0 / training::kPi,
                        command.pitch * 180.0 / training::kPi,
                        command.control ? "TRACK" : "LOST",
                        command.shoot ? " FIRE" : "");
          cv::putText(input->image, cmd_line, cv::Point(24, input->image.rows - 60),
                      cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 200, 255), 2, cv::LINE_AA);
        }
        if (target) {
          std::snprintf(line, sizeof(line), "PnP dist: %.2f m", target->position.norm());
        } else {
          std::snprintf(line, sizeof(line), "PnP dist: --");
        }
        cv::putText(input->image, line, cv::Point(24, 106), cv::FONT_HERSHEY_SIMPLEX,
                    0.7, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
        if (has_pose_error) {
          std::snprintf(line, sizeof(line), "static pose err vs GT: %.1f cm", last_pose_error * 100.0);
          cv::putText(input->image, line, cv::Point(24, 140), cv::FONT_HERSHEY_SIMPLEX,
                      0.7, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
        }
        if (target) {
          // PnP 解出的装甲板世界坐标 + 与仿真真值的对比。
          const Eigen::Vector3d pos_world = target->position + input->gimbal_origin;
          std::snprintf(line, sizeof(line), "POS (%.2f, %.2f, %.2f) m",
                        pos_world.x(), pos_world.y(), pos_world.z());
          cv::putText(input->image, line, cv::Point(24, 174),
                      cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

          const Eigen::Vector3d hint_gimbal = input->imu_q.inverse() * target->position;
          if (const auto gt = training::io::nearestArmorInGimbal(hint_gimbal)) {
            const Eigen::Vector3d gt_world = input->imu_q * (*gt) + input->gimbal_origin;
            const double err = (pos_world - gt_world).norm();
            std::snprintf(line, sizeof(line), "GT  (%.2f, %.2f, %.2f) m",
                          gt_world.x(), gt_world.y(), gt_world.z());
            cv::putText(input->image, line, cv::Point(24, 204),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
            std::snprintf(line, sizeof(line), "POS err vs GT: %.1f cm", err * 100.0);
            cv::putText(input->image, line, cv::Point(24, 234),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
          }
        }
        if (devices.config.show_prediction && has_pred_error) {
          std::snprintf(line, sizeof(line), "pred error @%dms: %.1f cm",
                        static_cast<int>(last_lead * 1000.0), last_pred_error * 100.0);
          cv::putText(input->image, line, cv::Point(24, input->image.rows - 24),
                      cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
        }
      }
    }
    if (interrupted) break;
    devices.write(command);

    if (input && devices.config.display) {
      if (recording) recorder.write(input->image);
      cv::imshow("RoboMaster training", input->image);
      if (!display_configured) {
        // 固定 1:1 显示并挪到左上角，录制时直接截 (0,0)-(1440,1080)。
        cv::moveWindow("RoboMaster training", 0, 0);
        cv::setWindowProperty("RoboMaster training", cv::WND_PROP_TOPMOST, 1);
        display_configured = true;
      }
      const int key = cv::waitKey(1);
      if (key == 27 || key == 'q') break;
    }
  }

  devices.close();
}
