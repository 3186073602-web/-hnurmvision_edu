#include "lessons.hpp"
#include "io_context.hpp"
#include "vision_gt.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <deque>
#include <cmath>
#include <vector>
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
    if (input) {
      const auto armors = training::lesson03_detection(input->image);
      const auto runes = training::lesson03_rune_detection(input->image);
      if (devices.config.display) {
        drawArmors(input->image, armors);
        for (const auto& rune : runes) drawRune(input->image, rune);
      }
      auto target = training::lesson04_tracking(
          armors, input->timestamp, input->imu_q, input->gimbal_origin, calibration, tracking);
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
        // 瞄准点 = 与蓝框完全一致的预测点：p + v·lead + ½a·lead²，
        // lead 用真实提前时间（处理延迟 + 飞行时间）。弹道只在这个点上解抬枪角。
        const double dt1_aim =
            std::chrono::duration<double>(training::Clock::now() - input->timestamp).count();
        const double dist_aim = target->position.norm();
        const double tf_aim = input->bullet_speed > 1.0 ? dist_aim / input->bullet_speed : 0.0;
        const double lead_aim = std::clamp(dt1_aim + tf_aim, 0.02, 0.6);
        training::Target aim_target = *target;
        aim_target.position = target->position + target->velocity * lead_aim +
                              0.5 * target->acceleration * lead_aim * lead_aim;
        aim_point_draw = aim_target.position;
        has_aim_point = true;
        aim_target.velocity.setZero();
        aim_target.acceleration.setZero();

        // 静止靶：算出的角度收敛后“定住”，不再跟着每帧噪声动。
        // 只有目标明显移动（速度 > 0.3 m/s）或丢失超过 0.5 s 才重新解算。
        static bool latched = false;
        static double latched_yaw = 0.0, latched_pitch = 0.0;
        static int stable_frames = 0;
        static int lost_frames = 0;
        static double prev_yaw = 0.0, prev_pitch = 0.0;

        const bool is_static = target->velocity.norm() < 0.3;
        const auto solved = training::lesson05_aiming(aim_target, input->timestamp, input->bullet_speed);

        // 小步长 + 死区：每帧最多转 0.5°，小于 0.15° 不动，避免闭环来回摆。
        static double cmd_yaw = 0.0, cmd_pitch = 0.0;
        static bool has_cmd = false;
        static double last_dist = 0.0;
        bool dist_jump = false;
        {
          const double d = target->position.norm();
          if (last_dist > 0.5 && std::abs(d - last_dist) / last_dist > 0.15) dist_jump = true;
          last_dist = d;
        }
        if (solved.control && !dist_jump) {
          constexpr double kMaxStep = 0.0087;   // 0.5°/帧
          constexpr double kDeadband = 0.0026;  // 0.15°
          constexpr double kServoGain = 0.15;
          const double fx = std::max(1.0, devices.config.camera_matrix[0]);
          const double fy = std::max(1.0, devices.config.camera_matrix[4]);
          const double cx0 = devices.config.camera_matrix[2];
          const double cy_ref = devices.config.camera_matrix[5] + 60.0;  // 命中时板略低于中心
          // 用“当前云台姿态 + 图像偏差”做伺服：不依赖 PnP 的世界坐标，
          // 因此不会出现“算出的方位比画面偏十几度”的问题。
          if (!has_cmd) {
            cmd_yaw = solved.yaw;
            cmd_pitch = solved.pitch;
            has_cmd = true;
          } else if (!armors.empty()) {
            const cv::Rect2f box = cv::boundingRect(armors.front().corners);
            const double cx = box.x + box.width * 0.5;
            const double cy = box.y + box.height * 0.5;
            // 速度前馈：移动靶要提前一个“飞行时间 + 处理延迟”的角度，
            // 否则伺服中心对准的是“现在的位置”，子弹到的时候目标已经跑了。
            // 横向速度做低通，抑制 PnP 噪声/换板带来的速度尖峰。
            static double v_lat_smooth = 0.0;
            static double a_lat_smooth = 0.0;
            static double prev_v_lat = 0.0;
            static int frames_since_reverse = 999;
            const Eigen::Vector3d v_cam_raw = input->imu_q.inverse() * target->velocity;
            const Eigen::Vector3d a_cam_raw = input->imu_q.inverse() * target->acceleration;
            v_lat_smooth = 0.88 * v_lat_smooth + 0.12 * v_cam_raw.y();
            a_lat_smooth = 0.88 * a_lat_smooth + 0.12 * a_cam_raw.y();
            // 换向检测：端点处速度符号翻转，此时线性外推必然过冲。
            if (v_lat_smooth * prev_v_lat < 0.0) frames_since_reverse = 0;
            else ++frames_since_reverse;
            prev_v_lat = v_lat_smooth;
            Eigen::Vector3d v_cam = v_cam_raw;
            v_cam.y() = v_lat_smooth;
            const double dist = std::max(0.5, target->position.norm());
            const double lead_s = std::clamp(
                std::chrono::duration<double>(training::Clock::now() - input->timestamp).count() +
                dist / std::max(1.0, input->bullet_speed), 0.02, 0.6);
            // 提前量系数：默认 0（先不加提前量，便于测基线 DPS）。
            // 需要时用环境变量打开：LEAD_GAIN=1.0
            static const double lead_gain = [] {
              const char* env = std::getenv("LEAD_GAIN");
              return env ? std::atof(env) : 1.0;
            }();
            // —— 正弦模型预测：往复目标的横向位置可写成
            //    x(t) = A·cos(ωt) + B·sin(ωt) + C
            // 用最近 2 s 的“去镜头转动后”的横向像素坐标做最小二乘，
            // 网格搜索 ω，再外推到命中时刻。端点处模型自然会折返。
            struct Sample { double t; double x; };
            static std::deque<Sample> hist;
            const double fx_now = std::max(1.0, devices.config.camera_matrix[0]);
            const double tnow = std::chrono::duration<double>(input->timestamp.time_since_epoch()).count();
            const Eigen::Matrix3d rot_now = input->imu_q.toRotationMatrix();
            const double yaw_now_p = std::atan2(rot_now(1, 0), rot_now(0, 0));
            // 用滤波后的横向位置（云台系 y，米）做模型拟合，比像素稳定。
            hist.push_back({tnow, target->position.y()});
            while (!hist.empty() && tnow - hist.front().t > 2.0) hist.pop_front();

            double sinus_lead_px = 0.0;
            if (hist.size() >= 20) {
              const double t0 = hist.front().t;
              const int n = static_cast<int>(hist.size());
              double best_sse = 1e18, best_A = 0, best_B = 0, best_C = 0, best_w = 1.0;
              for (double w = 0.8; w <= 2.6; w += 0.1) {
                // 线性最小二乘：[cos(w t), sin(w t), 1]
                Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
                Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
                for (const auto& smp : hist) {
                  const double tt = smp.t - t0;
                  const Eigen::Vector3d row(std::cos(w * tt), std::sin(w * tt), 1.0);
                  m += row * row.transpose();
                  rhs += row * smp.x;
                }
                if (std::abs(m.determinant()) < 1e-9) continue;
                const Eigen::Vector3d coef = m.ldlt().solve(rhs);
                double sse = 0.0;
                for (const auto& smp : hist) {
                  const double tt = smp.t - t0;
                  const double fit = coef(0) * std::cos(w * tt) + coef(1) * std::sin(w * tt) + coef(2);
                  sse += (fit - smp.x) * (fit - smp.x);
                }
                if (sse < best_sse) {
                  best_sse = sse; best_A = coef(0); best_B = coef(1); best_C = coef(2); best_w = w;
                }
              }
              const double tt = (tnow - t0) + lead_s;
              const double y_pred = best_A * std::cos(best_w * tt) + best_B * std::sin(best_w * tt) + best_C;
              const double y_now = best_A * std::cos(best_w * (tnow - t0)) +
                                   best_B * std::sin(best_w * (tnow - t0)) + best_C;
              const double dist_now = std::max(0.5, target->position.norm());
              sinus_lead_px = std::clamp(fx_now * (y_pred - y_now) / dist_now, -100.0, 100.0);
              if (std::getenv("AIM_LOG") != nullptr) {
                static int sl = 0;
                if (++sl % 30 == 0) {
                  std::fprintf(stderr, "[sin] w=%.2f A=%.1f B=%.1f lead_px=%.1f n=%d\n",
                               best_w, best_A, best_B, sinus_lead_px, n);
                }
              }
            }

            // 位移 = v·t + ½a·t²（加速度反向时自动回收），换向后 8 帧内不加提前量。
            double lead_disp = v_lat_smooth * lead_s + 0.5 * a_lat_smooth * lead_s * lead_s;
            if (frames_since_reverse < 8) lead_disp = 0.0;
            // 位移限幅：端点处速度估计滞后会让外推多走一截，限制最大提前位移。
            lead_disp = std::clamp(lead_disp, -0.15, 0.15);
            const double lead_px = std::clamp(lead_gain * (lead_disp / dist) * fx,
                                              -80.0, 80.0);
            // 模型预测优先（往复目标），没有足够数据时退回匀速项。
            const double ff_px = (hist.size() >= 20) ? lead_gain * sinus_lead_px : lead_px;
            const double cx_set = cx0 + ff_px;
            if (std::getenv("AIM_LOG") != nullptr) {
              static int lg = 0;
              if (++lg % 30 == 0) {
                std::fprintf(stderr, "[lead] v_lat=%.3f a_lat=%.3f lead=%.3fs offset_px=%.1f rev=%d\n",
                             v_lat_smooth, a_lat_smooth, lead_s, lead_px, frames_since_reverse);
              }
            }
            // 比例 + 积分：纯比例跟随匀速目标会留下恒定稳态误差（落后），
            // 积分项负责把这个误差消掉。
            const double err_yaw = (cx_set - cx) / fx;
            static double yaw_i = 0.0;
            static const double ki = [] {
              const char* env = std::getenv("SERVO_KI");
              return env ? std::atof(env) : 0.05;
            }();
            yaw_i = std::clamp(yaw_i + ki * err_yaw, -0.08, 0.08);  // 抗积分饱和
            double dy = kServoGain * err_yaw + yaw_i;
            // pitch 固定为标定值：弹道解算值会通过 PnP 的 z 形成正反馈，
            // 越抬越高（实测从 27.5° 漂到 31°）。只让 yaw 闭环。
            const double pitch_fixed = devices.config.static_pitch_deg * training::kPi / 180.0;
            double dp = pitch_fixed - cmd_pitch;
            (void)cy_ref;
            dy = std::clamp(dy, -kMaxStep, kMaxStep);
            dp = std::clamp(dp, -kMaxStep, kMaxStep);
            if (std::abs(dy) > kDeadband) cmd_yaw += dy;
            if (std::abs(dp) > kDeadband) cmd_pitch += dp;
            // 防跑飞：指令与 PnP 解算方位差超过 45° 时重新同步，避免绕圈。
            double diff = solved.yaw - cmd_yaw;
            while (diff > M_PI) diff -= 2 * M_PI;
            while (diff < -M_PI) diff += 2 * M_PI;
            if (std::abs(diff) > 0.785) cmd_yaw = solved.yaw;
          }
        }

        if (!latched && solved.control && !dist_jump) {
          if (is_static) {
            const double dy = std::abs(solved.yaw - prev_yaw);
            const double dp = std::abs(solved.pitch - prev_pitch);
            if (dy < 0.005 && dp < 0.005) ++stable_frames; else stable_frames = 0;
            if (stable_frames >= 15) {  // 连续 15 帧（≈0.5 s）几乎不动 → 定住
              latched = true;
              latched_yaw = solved.yaw;
              latched_pitch = solved.pitch;
            }
          } else {
            stable_frames = 0;
          }
        }
        if (latched && is_static) {
          command.control = true;
          command.yaw = latched_yaw;
          command.pitch = latched_pitch;
          if (devices.config.allow_fire) command.shoot = true;
          lost_frames = 0;
        } else if (solved.control) {
          latched = false;
          command.control = true;
          command.yaw = cmd_yaw;      // 用限幅后的指令
          command.pitch = cmd_pitch;
          if (devices.config.allow_fire) command.shoot = true;
          prev_yaw = solved.yaw;
          prev_pitch = solved.pitch;
        } else {
          latched = false;
          has_cmd = false;
          command = solved;
        }
        // 火控：有解且允许开火时持续请求发射；云台对齐后弹丸自然命中。
        if (command.control && devices.config.allow_fire) command.shoot = true;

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

        Eigen::Vector3d pred_offset = target->velocity * kPredictAhead +
                                      0.5 * target->acceleration * kPredictAhead * kPredictAhead;
        if (pred_offset.norm() > 0.15) pred_offset *= 0.15 / pred_offset.norm();
        const Eigen::Vector3d predicted = target->position + pred_offset;
        // 记录预测时对应的“目标时刻”，到点后再比较误差。
        const double predicted_at_time = now_sec + kPredictAhead;
        predictions.emplace_back(predicted_at_time, predicted);
        last_lead = kPredictAhead;

        // 预测框：直接在图像空间预测，并扣掉镜头自身转动引起的像素流，
        // 这样云台怎么转，框都不会跟着漂。
        if (devices.config.show_prediction && !armors.empty()) {
          const cv::Rect2f box = cv::boundingRect(armors.front().corners);
          const double cx = box.x + box.width * 0.5;
          const double cy = box.y + box.height * 0.5;

          static double prev_cx = 0.0, prev_cy = 0.0, prev_t = 0.0;
          static double prev_yaw = 0.0, prev_pitch = 0.0;
          static bool has_prev = false;
          const double now_s =
              std::chrono::duration<double>(input->timestamp.time_since_epoch()).count();
          const Eigen::Matrix3d rot = input->imu_q.toRotationMatrix();
          const double yaw_now = std::atan2(rot(1, 0), rot(0, 0));
          const double pitch_now = std::asin(std::clamp(-rot(2, 0), -1.0, 1.0));

          double vx_obj = 0.0, vy_obj = 0.0;
          if (has_prev) {
            const double dt = std::clamp(now_s - prev_t, 1e-3, 0.2);
            const double fx = std::max(1.0, devices.config.camera_matrix[0]);
            const double fy = std::max(1.0, devices.config.camera_matrix[4]);
            // 画面流 = 目标运动 − 镜头转动；扣掉镜头项后只剩目标自身运动。
            vx_obj = (cx - prev_cx) / dt + (yaw_now - prev_yaw) / dt * fx;
            vy_obj = (cy - prev_cy) / dt - (pitch_now - prev_pitch) / dt * fy;
          }
          prev_cx = cx; prev_cy = cy; prev_t = now_s;
          prev_yaw = yaw_now; prev_pitch = pitch_now; has_prev = true;

          const double lead = std::clamp(last_lead, 0.02, 0.6);
          const double px = std::clamp(cx + vx_obj * lead, 0.0, input->image.cols - 1.0);
          const double py = std::clamp(cy + vy_obj * lead, 0.0, input->image.rows - 1.0);
          const cv::Rect2f rect(static_cast<float>(px - box.width * 0.5),
                                static_cast<float>(py - box.height * 0.5),
                                box.width, box.height);
          cv::rectangle(input->image, rect, cv::Scalar(255, 200, 0), 2, cv::LINE_AA);
          char pred_label[32];
          std::snprintf(pred_label, sizeof(pred_label), "PRED %dms",
                        static_cast<int>(lead * 1000.0));
          cv::putText(input->image, pred_label,
                      cv::Point(static_cast<int>(rect.x), static_cast<int>(rect.y) - 6),
                      cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 200, 0), 1, cv::LINE_AA);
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
        if (has_aim_point) {
          if (const auto aim_px = projectWorld(aim_point_draw + input->gimbal_origin,
                                               input->imu_q, input->gimbal_origin, calibration)) {
            const int cx = static_cast<int>(aim_px->x);
            const int cy = static_cast<int>(aim_px->y);
            cv::drawMarker(input->image, cv::Point(cx, cy), cv::Scalar(0, 0, 255),
                           cv::MARKER_CROSS, 24, 2, cv::LINE_AA);
            cv::putText(input->image, "AIM", cv::Point(cx + 14, cy - 10),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
          }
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
