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
    static double last_cmd_yaw = -training::kPi * 0.5;
    static double last_sent_cmd = -training::kPi * 0.5;   // 上一帧真正发出的 yaw
    static int lost_streak = 0;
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

      // 固定 yaw 偏置：补偿相机→云台外参的残余误差（固定角 -90 命中、PnP 却是 -88.9）。
      if (target && devices.config.pnp_yaw_trim_deg != 0.0) {
        const double ang = devices.config.pnp_yaw_trim_deg * training::kPi / 180.0;
        const double c = std::cos(ang), s_ = std::sin(ang);
        Eigen::Matrix3d rz;
        rz << c, -s_, 0, s_, c, 0, 0, 0, 1;
        training::Target t = *target;
        t.position = rz * target->position;
        t.velocity = rz * target->velocity;
        t.acceleration = rz * target->acceleration;
        target = t;
      }

      if (devices.config.detect_only) {
        // 只检测：不向云台发任何指令，云台保持不动，只画目标框。
        command = training::Command{};
      } else if (std::getenv("CALIB_SWEEP") != nullptr) {
        static double phase = 0.0;
        phase += 0.02;
        command.control = true;
        command.shoot = false;
        command.yaw = last_cmd_yaw + 0.10 * std::sin(phase * 0.9);  // 在最后方位附近扫描
        command.pitch = 27.5 * training::kPi / 180.0;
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

        // 静止判定用平滑速度：单帧噪声约 0.4 m/s，直接用会让锁存永远不触发，
        // 云台就一直停在“图像居中”位置（有 ~1.5° 的视差偏差）→ 打不中。
        static double v_static_smooth = 0.0;
        v_static_smooth = 0.9 * v_static_smooth + 0.1 * target->velocity.norm();
        // 静止判定必须严格：速度噪声约 0.4 m/s，阈值放到 0.7 会把平移靶误判成静止，
        // 于是指令被硬切到标定角 → 云台猛甩、丢靶、抽搐（实测命中率掉到 15%）。
        // 改用“位置抖动 + 速度 + 方位接近标定角”三重条件。
        static std::deque<Eigen::Vector3d> static_pos_hist;
        static_pos_hist.push_back(target->position);
        while (static_pos_hist.size() > 60) static_pos_hist.pop_front();  // 2 秒窗口（平移靶半周期就动 1 m）
        double pos_spread = 1e9;
        if (static_pos_hist.size() >= 60) {
          Eigen::Vector3d mean = Eigen::Vector3d::Zero();
          for (const auto& q : static_pos_hist) mean += q;
          mean /= static_cast<double>(static_pos_hist.size());
          double acc = 0.0;
          for (const auto& q : static_pos_hist) acc += (q - mean).squaredNorm();
          pos_spread = std::sqrt(acc / static_cast<double>(static_pos_hist.size()));
        }
        const double bearing_deg =
            std::atan2(target->position.y(), target->position.x()) * 180.0 / training::kPi;
        const bool near_calib = std::abs(bearing_deg - devices.config.static_yaw_deg) < 8.0;
        static const bool no_latch = std::getenv("NO_LATCH") != nullptr;
        // 静止判据：2 秒内“指令自身”的摆幅。
        // 位置估计对静止靶也会摆动 ±0.4 m（云台耦合），所以不能用位置；
        // 但云台是否在动是可信的：静止靶指令几乎不变，平移靶必须 ±10° 摆动。
        static std::deque<double> cmd_hist;
        cmd_hist.push_back(last_sent_cmd);
        while (cmd_hist.size() > 60) cmd_hist.pop_front();
        double cm = 0.0;
        for (double v : cmd_hist) cm += v;
        cm /= static_cast<double>(cmd_hist.size());
        double cmd_span = 0.0;
        for (double v : cmd_hist) cmd_span = std::max(cmd_span, std::abs(v - cm));
        const bool is_static = !no_latch && (cmd_hist.size() >= 60) &&
                               (cmd_span < 0.06) && near_calib;   // 摆幅 < 3.4°
        const auto solved = training::lesson05_aiming(aim_target, input->timestamp, input->bullet_speed);

        // 小步长 + 死区：每帧最多转 0.5°，小于 0.15° 不动，避免闭环来回摆。
        static double cmd_yaw = 0.0, cmd_pitch = 0.0;
        static bool has_cmd = false;
        static double last_dist = 0.0;
        bool dist_jump = false;
        bool set_flag = false;
        {
          const double d = target->position.norm();
          if (last_dist > 0.5 && std::abs(d - last_dist) / last_dist > 0.15) dist_jump = true;
          last_dist = d;
        }
        // ==== 上限实验：用真值直接瞄准（GT_AIM）====
        static const bool gt_aim = std::getenv("GT_AIM") != nullptr;
        if (gt_aim && target) {
          // 按图像投影匹配真值：把每块 GT 装甲板投影到画面，
          // 选与检测框中心最近的，避免“最近位置”匹配到别的板。
          std::optional<Eigen::Vector3d> gt_match;
          {
            const double fx = devices.config.camera_matrix[0];
            const double fy = devices.config.camera_matrix[4];
            const double cx0 = devices.config.camera_matrix[2];
            const double cy0 = devices.config.camera_matrix[5];
            const Eigen::Matrix3d Rcg = calibration.camera_to_gimbal;
            const Eigen::Vector3d tcg = calibration.camera_to_gimbal_translation;
            double bu = -1, bv = -1;
            if (!armors.empty()) {
              const cv::Rect2f r = cv::boundingRect(armors.front().corners);
              bu = r.x + r.width * 0.5;
              bv = r.y + r.height * 0.5;
            }
            double best_px = 40.0;  // 40 像素门限
            for (const auto& g : training::io::allArmorsInGimbal()) {
              if (g.norm() > 6.0) continue;
              const Eigen::Vector3d pc = Rcg.transpose() * (g - tcg);
              if (pc.z() <= 0.1) continue;
              const double u = fx * pc.x() / pc.z() + cx0;
              const double v = fy * pc.y() / pc.z() + cy0;
              if (bu < 0) continue;
              const double d = std::hypot(u - bu, v - bv);
              if (d < best_px) { best_px = d; gt_match = g; }
            }
          }
          if (gt_match) {
            const Eigen::Vector3d* gtp = &*gt_match;
            const Eigen::Matrix3d rot = input->imu_q.toRotationMatrix();
            const double gyaw = std::atan2(rot(1, 0), rot(0, 0));
            const double rel = std::atan2(gtp->y(), gtp->x());
            // 真值角速度（差分+平滑），用于上限实验的提前量
            static double prev_rel = rel, rel_s = rel, prev_t = 0.0;
            static bool init_r = false;
            const double t_now = std::chrono::duration<double>(
                input->timestamp.time_since_epoch()).count();
            double gt_om = 0.0;
            if (!init_r) { prev_rel = rel; rel_s = rel; prev_t = t_now; init_r = true; }
            else {
              rel_s = 0.8 * rel_s + 0.2 * rel;
              const double dt_r = t_now - prev_t;
              if (dt_r > 1e-3) {
                double d = rel_s - prev_rel;
                while (d > M_PI) d -= 2.0 * M_PI;
                while (d < -M_PI) d += 2.0 * M_PI;
                gt_om = d / dt_r;
              }
              prev_rel = rel_s;
              prev_t = t_now;
            }
            command.control = true;
            const double tfl = std::max(0.3, target->position.norm()) /
                               std::max(1.0, input->bullet_speed);
            static const double gt_lead_k = [] {
              const char* e = std::getenv("GT_LEAD");
              return e ? std::atof(e) : 1.0;
            }();
            const double lead_gt = std::clamp(gt_lead_k * gt_om * (tfl + 0.03), -0.07, 0.07);
            command.yaw = gyaw + rel + lead_gt;
            // 抬枪角用弹道解算（可能目标距离与静止靶不同）
            command.pitch = devices.config.static_pitch_deg * training::kPi / 180.0;
            command.shoot = devices.config.allow_fire;
            set_flag = true;
          }
        }

        // ==== 参考实现瞄准（REF_AIM=1）====
        // 与课程参考实现一致：PnP/跟踪结果直接进 lesson05，绝对角下发，
        // 不做图像伺服、不做锁存、不加视差/trim 补偿。
        static const bool ref_aim = std::getenv("REF_AIM") != nullptr;
        if (ref_aim) {
          const auto sol_ref = training::lesson05_aiming(*target, input->timestamp,
                                                         input->bullet_speed);
          if (sol_ref.control) {
            command = sol_ref;
            command.control = true;
            if (std::getenv("REF_FIXED_PITCH") != nullptr) {
              command.pitch = devices.config.static_pitch_deg * training::kPi / 180.0;
            }
            command.shoot = devices.config.allow_fire;
            set_flag = true;
          } else {
            command = sol_ref;
            set_flag = true;
          }
        }

        // ==== 周期预测瞄准（PERIOD_PRED=1）====
        // 目标为周期 T 的正弦往复 ⇒ yaw(t+lead) ≈ yaw(t+lead-T)。
        // 用“上一周期同相位”的实测方位直接作为指令，完全绕开速度估计。
        static const bool period_pred = std::getenv("PERIOD_PRED") != nullptr;
        if (period_pred && target) {
          static std::deque<std::pair<double, double>> yaw_hist;  // (t, world_yaw)
          const double t_meas = training::lastMeasuredWorldYawTime();
          const double y_meas = training::lastMeasuredWorldYaw();
          if (!yaw_hist.empty() && t_meas <= yaw_hist.back().first) {
            // 同一帧不要重复记录
          } else {
            yaw_hist.emplace_back(t_meas, y_meas);
            while (!yaw_hist.empty() && t_meas - yaw_hist.front().first > 12.0) yaw_hist.pop_front();
          }
          const double now_s = std::chrono::duration<double>(
              training::Clock::now().time_since_epoch()).count();
          const double period = std::max(0.5, training::targetPeriod());
          const double dist_p = std::max(0.3, target->position.norm());
          const double t_flight = dist_p / std::max(1.0, input->bullet_speed);
          const double lead_t = std::clamp(now_s - t_meas + t_flight, 0.02, 0.6);
          const double t_query = now_s + lead_t - period;
          // 在历史里插值
          bool found = false;
          double y_pred = 0.0;
          // 历史不足一个周期时不要用（会给出垃圾预测），回退到伺服。
          const bool enough = !yaw_hist.empty() && yaw_hist.front().first <= t_query;
          for (std::size_t i = 1; enough && i < yaw_hist.size(); ++i) {
            if (yaw_hist[i].first >= t_query) {
              const auto& a = yaw_hist[i - 1];
              const auto& b = yaw_hist[i];
              const double w = (b.first > a.first) ? (t_query - a.first) / (b.first - a.first) : 0.0;
              y_pred = a.second + w * (b.second - a.second);
              found = true;
              break;
            }
          }
          if (std::getenv("PPER_DBG") != nullptr) {
            static int pd = 0;
            if (++pd % 20 == 0) {
              std::fprintf(stderr, "[pper] n=%zu tq=%.2f pred=%.2f meas=%.2f dt=%.3f\n",
                           yaw_hist.size(), t_query, y_pred * 180.0 / training::kPi,
                           y_meas * 180.0 / training::kPi, now_s - t_meas);
            }
          }
          if (found) {
            command.control = true;
            command.yaw = y_pred;
            command.pitch = devices.config.static_pitch_deg * training::kPi / 180.0;
            command.shoot = devices.config.allow_fire;
            set_flag = true;
          }
        }

        // ==== 直接角度瞄准（DIRECT_YAW=1）====
        // 用“测量时刻的世界方位 + 角速度×延迟”直接给指令，绕开滤波器的位置状态。
        // 依据：实测 PnP 方位与检测框中心的残差 <0.1 px，测量本身是精确的。
        static const bool direct_yaw = std::getenv("DIRECT_YAW") != nullptr;
        if (direct_yaw && target) {
          const double now_s = std::chrono::duration<double>(
              training::Clock::now().time_since_epoch()).count();
          const double dt_meas = std::max(0.0, now_s - training::lastMeasuredWorldYawTime());
          const double dist_d = std::max(0.3, target->position.norm());
          const double t_flight = dist_d / std::max(1.0, input->bullet_speed);
          const double lead_t = dt_meas + t_flight;
          command.control = true;
          static const double dir_omega = [] {
            const char* e = std::getenv("DIR_OMEGA");
            return e ? std::atof(e) : 1.0;
          }();
          static const double dir_trim = [] {
            const char* e = std::getenv("DIR_TRIM");
            return e ? std::atof(e) : 0.0;
          }();
          // 角速度限幅 + 提前角限幅：换板瞬间 ω 会尖峰，直接用会把云台甩飞。
          const double om = std::clamp(dir_omega * training::lastTargetOmega(), -1.2, 1.2);
          double lead_ang = std::clamp(om * lead_t, -0.07, 0.07);   // ±4°
          command.yaw = training::lastMeasuredWorldYaw() + lead_ang +
                        dir_trim * training::kPi / 180.0;
          command.pitch = devices.config.static_pitch_deg * training::kPi / 180.0;
          command.shoot = devices.config.allow_fire;
          set_flag = true;
          if (std::getenv("DIR_DBG") != nullptr) {
            static int dd = 0;
            if (++dd % 10 == 0) {
              const Eigen::Matrix3d rot = input->imu_q.toRotationMatrix();
              const double gyaw = std::atan2(rot(1, 0), rot(0, 0));
              double gt_yaw = 0.0;
              const Eigen::Vector3d hint = input->imu_q.inverse() * target->position;
              if (auto gt = training::io::nearestArmorInGimbal(hint); gt && gt->norm() < 6.0) {
                gt_yaw = gyaw + std::atan2(gt->y(), gt->x());
              }
              std::fprintf(stderr, "[dir] meas_yaw=%.2f cmd=%.2f gimbal=%.2f gt_world=%.2f\n",
                           training::lastMeasuredWorldYaw() * 180.0 / training::kPi,
                           command.yaw * 180.0 / training::kPi,
                           gyaw * 180.0 / training::kPi, gt_yaw * 180.0 / training::kPi);
            }
          }
        }

        // ==== 绝对角瞄准（结构实验）====
        // 直接用“谐波预测方位 + 弹道抬枪角”作为指令，不再走图像伺服积分。
        static const bool abs_aim = std::getenv("ABS_AIM") != nullptr;
        if (abs_aim && target) {
          const double lead_abs = std::clamp(
              std::chrono::duration<double>(training::Clock::now() - input->timestamp).count() +
              std::max(0.3, target->position.norm()) / std::max(1.0, input->bullet_speed),
              0.02, 0.6);
          const double w_abs = 2.0 * training::kPi /
                               std::max(0.5, training::targetPeriod());
          const Eigen::Vector3d p_abs = target->position;
          const Eigen::Vector3d v_abs = target->velocity;
          const Eigen::Vector3d a_abs = target->acceleration;
          Eigen::Vector3d pred_abs;
          if (v_abs.norm() > 0.3) {
            const Eigen::Vector3d c_abs = p_abs + a_abs / (w_abs * w_abs);
            pred_abs = c_abs + (p_abs - c_abs) * std::cos(w_abs * lead_abs) +
                       v_abs * (std::sin(w_abs * lead_abs) / w_abs);
          } else {
            pred_abs = p_abs + v_abs * lead_abs + 0.5 * a_abs * lead_abs * lead_abs;
          }
          Eigen::Vector3d off = pred_abs - p_abs;
          if (off.norm() > 0.30) off *= 0.30 / off.norm();
          pred_abs = p_abs + off;
          training::Target t_abs = *target;
          t_abs.position = pred_abs;
          t_abs.velocity.setZero();
          t_abs.acceleration.setZero();
          const auto sol_abs =
              training::lesson05_aiming(t_abs, input->timestamp, input->bullet_speed);
          if (sol_abs.control) {
            command.control = true;
            command.yaw = sol_abs.yaw + devices.config.aim_yaw_trim_deg * training::kPi / 180.0;
            command.pitch = sol_abs.pitch;
            command.shoot = devices.config.allow_fire;
          } else {
            command = sol_abs;
          }
        } else if (set_flag) {
          // 已由 GT_AIM 设置指令
        } else if (solved.control && !dist_jump) {
          constexpr double kMaxStep = 0.0087;   // 0.5°/帧
          const double kDeadband = 0.0026;  // 0.15°，静止时不因噪声动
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
            // 预测前馈：停止距离模型。
            // 若在提前时间内目标会减速到零，就预测停在停止点，而不是越过它。
            static double v_lat = 0.0, a_lat = 0.0;
            // 扣除相机自身转动带来的“视在速度”：
            // 相机以 ω 转动时，静止目标的测量速度 ≈ −ω × p，
            // 因此 v_真 = v_测量 + ω × p。
            static Eigen::Quaterniond prev_q = Eigen::Quaterniond::Identity();
            static bool has_prev_q = false;
            static double prev_q_t = 0.0;
            const double now_q = std::chrono::duration<double>(
                input->timestamp.time_since_epoch()).count();
            Eigen::Vector3d omega_body = Eigen::Vector3d::Zero();
            if (has_prev_q && now_q > prev_q_t + 1e-4) {
              const Eigen::Quaterniond dq = prev_q.conjugate() * input->imu_q;
              Eigen::AngleAxisd aa(dq);
              omega_body = aa.axis() * (aa.angle() / (now_q - prev_q_t));
            }
            prev_q = input->imu_q;
            prev_q_t = now_q;
            has_prev_q = true;
            static const double ego_comp = [] {
              const char* env = std::getenv("EGO_COMP");
              return env ? std::atof(env) : 0.0;
            }();
            const Eigen::Vector3d v_ego = ego_comp * omega_body.cross(target->position);
            const Eigen::Vector3d v_true = target->velocity + v_ego;

            const Eigen::Vector3d v_cam = input->imu_q.inverse() * v_true;
            const Eigen::Vector3d a_cam = input->imu_q.inverse() * target->acceleration;
            v_lat = 0.8 * v_lat + 0.2 * v_cam.y();
            a_lat = 0.8 * a_lat + 0.2 * a_cam.y();
            const double dist_now = std::max(0.5, target->position.norm());
            // 伺服本身是一阶滞后：增益 0.15、30 fps 时时间常数约 1/(0.15×30) ≈ 0.22 s。
            // 这段滞后不算在“飞行时间”里，必须单独补，否则永远慢半拍。
            static const double servo_lag = [] {
              const char* env = std::getenv("SERVO_LAG");
              // 实测最优 0.45（4 次均值 32.8%，基线 0.20 为 27.1%）
              return env ? std::atof(env) : 0.45;
            }();
            const double lead_s = std::clamp(
                std::chrono::duration<double>(training::Clock::now() - input->timestamp).count() +
                dist_now / std::max(1.0, input->bullet_speed) + servo_lag, 0.02, 0.8);
            // 谐波（正弦）预测：假定目标横向往复周期已知（默认 4 s）。
            // 旋转中心 c 由 a = -ω²(p-c) 反推，预测式天然在端点折返：
            //   p(t) = c + (p-c)·cos(ωt) + v·sin(ωt)/ω
            double lead_disp = 0.0;
            const bool is_still = std::abs(v_lat) < 0.15 && std::abs(a_lat) < 0.6;
            // 谐波预测的启用带“迟滞”：一旦认为在动就保持，
            // 只有连续 20 帧几乎静止才关闭，避免走走停停。
            static bool harm_active = false;
            static int still_frames = 0;
            const bool moving_now = std::abs(v_lat) > 0.20;
            const bool quiet_now = std::abs(v_lat) < 0.10 && std::abs(a_lat) < 0.4;
            if (moving_now) { harm_active = true; still_frames = 0; }
            else if (quiet_now && ++still_frames > 20) harm_active = false;
            if (harm_active && target->acceleration.norm() < 3.0) {
              static const double period = [] {
                const char* env = std::getenv("TARGET_PERIOD");
                return env ? std::atof(env) : 4.0;
              }();
              const double w = 2.0 * training::kPi / std::max(0.5, period);
              const Eigen::Vector3d p = target->position;
              const Eigen::Vector3d vel = target->velocity;
              const Eigen::Vector3d acc = target->acceleration;
              const Eigen::Vector3d center = p + acc / (w * w);
              const double t = lead_s;
              const Eigen::Vector3d disp_world =
                  (p - center) * (std::cos(w * t) - 1.0) + vel * (std::sin(w * t) / w);
              const Eigen::Vector3d disp_gimbal = input->imu_q.inverse() * disp_world;
              lead_disp = disp_gimbal.y();  // 横向（云台系 y，左正）
            }
            lead_disp = std::clamp(lead_disp, -0.15, 0.15);
            static const double lead_gain = [] {
              // 实测（三轮平均）：1.3 约 33.5%，1.5 约 30.8%，1.1 约 24%。
              const char* env = std::getenv("LEAD_GAIN");
              return env ? std::atof(env) : 1.3;
            }();
            const double lead_px_raw =
                std::clamp(lead_gain * (lead_disp / dist_now) * fx,
                           -[] { const char* e = std::getenv("LEAD_CLAMP");
                                 return e ? std::atof(e) : 80.0; }(),
                            [] { const char* e = std::getenv("LEAD_CLAMP");
                                 return e ? std::atof(e) : 80.0; }());
            // 输出平滑 + 每帧限速：抑制加速度噪声和换板带来的突变。
            static double lead_px_smooth = 0.0;
            const double tau_px = 0.75 * lead_px_raw + 0.25 * lead_px_smooth;
            static const double lead_step = [] {
              const char* e = std::getenv("LEAD_STEP");
              return e ? std::atof(e) : 4.0;
            }();
            double step = std::clamp(tau_px - lead_px_smooth, -lead_step, lead_step);
            if (is_still && std::abs(lead_px_smooth) > 1.0) {
              step = std::clamp(-lead_px_smooth, -12.0, 12.0);  // 静止时快速回零
            }
            lead_px_smooth += step;
            const double lead_px = lead_px_smooth;
            // 提前量的方向：目标向左移动时，镜头要往左多转一点，
            // 当前板应出现在画面偏右处 → 设定点在中心右侧。
            // 实测黄点落在板后方，说明符号需取反。
            static int fast_frames = 0;
            if (!is_still && std::abs(v_lat) > 0.25) ++fast_frames;
            else fast_frames = 0;

            // 角速度前馈：cmd += ω_target·dt。
            // 让云台以“目标的速度”转动，而不是等误差出现再追；
            // 伺服只负责修正残差，因此能保持相对静止。
            static double prev_ff_t = 0.0;
            const double now_ff = std::chrono::duration<double>(
                input->timestamp.time_since_epoch()).count();
            double dt_ff = 0.033;
            if (prev_ff_t > 0.0) dt_ff = std::clamp(now_ff - prev_ff_t, 0.005, 0.1);
            prev_ff_t = now_ff;
            static const double ff_gain = [] {
              const char* env = std::getenv("SERVO_FF");
              return env ? std::atof(env) : 0.0;
            }();
            // 只有确实在运动时才前馈；静止靶的残余速度噪声不参与。
            const double omega_ff =
                (fast_frames >= 8) ? (v_lat / dist_now) * ff_gain : 0.0;

            // 相机在枪管右侧 6 cm：静止时让板停在中心左侧约 25 px（枪口对准）；
            // 移动时仍用图像居中 + 提前量（实测这样命中更高）。
            // 视差偏移：静止必须全量（这是静止命中的关键），
            // 移动时会略微降低命中但不影响可打中，权衡后保留全量。
            // ==== 图像域提前量（结构级改动）====
            // 从检测框像素运动推算目标角速度，并扣掉云台自身转动造成的像素流，
            // 使 yaw 控制完全不依赖 PnP 世界坐标，不受“云台-位置耦合”影响。
            static const bool img_lead = std::getenv("IMG_LEAD") != nullptr;
            static double img_prev_cx = 0.0, img_prev_t = 0.0, img_dcx = 0.0;
            static double img_prev_cmd = 0.0;
            double lead_px_img = 0.0;
            {
              const double t_img = std::chrono::duration<double>(
                  input->timestamp.time_since_epoch()).count();
              if (img_lead && img_prev_t > 0.0) {
                const double dt_i = std::clamp(t_img - img_prev_t, 0.005, 0.1);
                const double omega_cmd = (cmd_yaw - img_prev_cmd) / dt_i;
                const double dcx_target = (cx - img_prev_cx) / dt_i - omega_cmd * fx;
                img_dcx = 0.7 * img_dcx + 0.3 * dcx_target;
              }
              img_prev_cx = cx;
              img_prev_t = t_img;
              img_prev_cmd = cmd_yaw;
              static const double img_sign = [] {
                const char* e = std::getenv("IMG_LEAD_SIGN");
                return e ? std::atof(e) : 1.0;
              }();
              if (img_lead) lead_px_img = std::clamp(img_sign * img_dcx * lead_s, -120.0, 120.0);
            }
            static const double bore_px = [] {
              const char* e = std::getenv("BORE_PX");
              return e ? std::atof(e) : 1e9;
            }();
            const double bore_used = (bore_px > 1e8) ? devices.config.bore_offset_px : bore_px;
            const double cx_base = cx0 - bore_used;
            double lead_px_use = lead_px;
            if (img_lead) lead_px_use = lead_px_img;
            // ==== 像素域周期预测（PX_PERIOD=1）====
            static const bool px_period = std::getenv("PX_PERIOD") != nullptr;
            static std::deque<std::pair<double, double>> dev_hist;  // (t, cx-cx0)
            double lead_px_px = 0.0;
            if (px_period) {
              const double t_px = std::chrono::duration<double>(
                  input->timestamp.time_since_epoch()).count();
              dev_hist.emplace_back(t_px, cx - cx0);
              while (!dev_hist.empty() && t_px - dev_hist.front().first > 10.0) dev_hist.pop_front();
              const double T = std::max(0.5, training::targetPeriod());
              const double t_q = t_px + lead_s - T;
              if (!dev_hist.empty() && dev_hist.front().first <= t_q) {
                for (std::size_t i = 1; i < dev_hist.size(); ++i) {
                  if (dev_hist[i].first >= t_q) {
                    const auto& a = dev_hist[i - 1];
                    const auto& b = dev_hist[i];
                    const double w = (b.first > a.first)
                        ? (t_q - a.first) / (b.first - a.first) : 0.0;
                    const double dev_pred = a.second + w * (b.second - a.second);
                    lead_px_px = dev_pred - (cx - cx0);   // Δ：未来偏移 - 当前偏移
                    break;
                  }
                }
              }
            }
            // ==== 投影未来位置（PROJ_LEAD=1）====
            // 用谐波模型预测 lead 后的位置，投影到图像作为伺服设定点。
            static const bool proj_lead = std::getenv("PROJ_LEAD") != nullptr;
            cv::Point2f proj_set(cx0, devices.config.camera_matrix[5]);
            bool proj_ok = false;
            if (proj_lead) {
              const double wq = 2.0 * training::kPi / std::max(0.5, training::targetPeriod());
              const Eigen::Vector3d pq = target->position;
              const Eigen::Vector3d vq = target->velocity;
              const Eigen::Vector3d aq = target->acceleration;
              const Eigen::Vector3d cq = pq + aq / (wq * wq);
              const Eigen::Vector3d p_pred = cq + (pq - cq) * std::cos(wq * lead_s) +
                                             vq * (std::sin(wq * lead_s) / wq);
              const Eigen::Vector3d pg = input->imu_q.inverse() * p_pred;
              const Eigen::Vector3d pc = calibration.camera_to_gimbal.transpose() *
                                         (pg - calibration.camera_to_gimbal_translation);
              if (pc.z() > 0.2) {
                const double fx_p = devices.config.camera_matrix[0];
                const double fy_p = devices.config.camera_matrix[4];
                const double cx_p = devices.config.camera_matrix[2];
                const double cy_p = devices.config.camera_matrix[5];
                proj_set = cv::Point2f(static_cast<float>(fx_p * pc.x() / pc.z() + cx_p),
                                       static_cast<float>(fy_p * pc.y() / pc.z() + cy_p));
                proj_ok = true;
              }
            }
            const double cx_set = proj_ok ? proj_set.x
                                          : (cx_base - lead_px_use - lead_px_px);
            aim_px_draw = cv::Point2f(static_cast<float>(cx_set),
                                      static_cast<float>(cy));
            has_aim_px = true;
            if (std::getenv("AIM_LOG") != nullptr) {
              static int lg = 0;
              if (++lg % 30 == 0) {
                std::fprintf(stderr, "[lead] v=%.3f a=%.3f disp=%.3f px=%.1f\n",
                             v_lat, a_lat, lead_disp, lead_px);
              }
            }
            // 实测：yaw 增大 → 画面里的板向右移；所以板在右（cx>cx_set）时要
            // 减小 yaw 才能把板拉到设定点。
            double dy = kServoGain * (cx_set - cx) / fx + omega_ff * dt_ff;

            // ==== 速度模式（VEL_MODE=1）====
            // 指令转速 = 模型角速度前馈 + 小增益位置修正。
            // 主流做法：让云台“以目标角速度转动”，位置误差只做慢修正，
            // 避免大误差追赶带来的相位滞后与过冲。
            static const bool vel_mode = std::getenv("VEL_MODE") != nullptr;
            if (vel_mode) {
              static const double kff = [] {
                const char* e = std::getenv("VEL_FF");
                return e ? std::atof(e) : 1.0;
              }();
              static const double kp_v = [] {
                const char* e = std::getenv("VEL_KP");
                return e ? std::atof(e) : 0.06;
              }();
              // 模型角速度（rad/s）：用谐波预测在 lead 处的方位变化率
              const double wv = 2.0 * training::kPi / std::max(0.5, training::targetPeriod());
              const Eigen::Vector3d pv = target->position;
              const Eigen::Vector3d vv = target->velocity;
              const Eigen::Vector3d av = target->acceleration;
              const Eigen::Vector3d cv = pv + av / (wv * wv);
              auto pred_at = [&](double dt) {
                return cv + (pv - cv) * std::cos(wv * dt) +
                       vv * (std::sin(wv * dt) / wv);
              };
              const Eigen::Vector3d pa = pred_at(lead_s);
              const Eigen::Vector3d pb = pred_at(lead_s + 0.05);
              double dth = std::atan2(pb.y(), pb.x()) - std::atan2(pa.y(), pa.x());
              while (dth > M_PI) dth -= 2.0 * M_PI;
              while (dth < -M_PI) dth += 2.0 * M_PI;
              const double omega_model = dth / 0.05;
              dy = kff * omega_model * dt_ff + kp_v * (cx_set - cx) / fx;
            }
            // pitch 固定为标定值：弹道解算值会通过 PnP 的 z 形成正反馈，
            // 越抬越高（实测从 27.5° 漂到 31°）。只让 yaw 闭环。
            const double pitch_fixed = devices.config.static_pitch_deg * training::kPi / 180.0;
            double dp = pitch_fixed - cmd_pitch;
            (void)cy_ref;
            // 自适应限速：误差大（换向、刚起步）时允许更快转动，
            // 误差小的时候保持 15°/s，避免静止靶抖动。
            // 只有在“持续运动”时才允许快速转向；静止靶一律小步长，
            // 否则 PnP 噪声会把云台推得来回动。
            const double err_px = std::abs(cx_set - cx);
            static const double step_cap = [] {
              const char* e = std::getenv("SERVO_STEP");
              return e ? std::atof(e) : 0.021;
            }();
            double step_limit = kMaxStep;            // 0.5°/帧 = 15°/s
            if (fast_frames >= 8) {
              if (err_px > 25.0) step_limit = step_cap;
              else if (err_px > 10.0) step_limit = std::min(step_cap, 0.013);
            }
            if (vel_mode) step_limit = std::max(step_limit, 0.025);
            dy = std::clamp(dy, -step_limit, step_limit);
            dp = std::clamp(dp, -kMaxStep, kMaxStep);
            const double deadband = fast_frames >= 8 ? 0.0010 : kDeadband;
            if (std::abs(dy) > deadband) cmd_yaw += dy;
            if (std::abs(dp) > kDeadband) cmd_pitch += dp;
            // 防跑飞：指令与 PnP 解算方位差超过 45° 时重新同步，避免绕圈。
            double diff = solved.yaw - cmd_yaw;
            while (diff > M_PI) diff -= 2 * M_PI;
            while (diff < -M_PI) diff += 2 * M_PI;
            if (std::abs(diff) > 0.785) cmd_yaw = solved.yaw;
          }
        }

        if (std::getenv("LAT_LOG") != nullptr) {
          static int lg = 0;
          if (++lg % 15 == 0) {
            std::fprintf(stderr, "[lat] static=%d latched=%d span=%.1fdeg spread=%.3f sol=%.1f\n",
                         static_cast<int>(is_static), static_cast<int>(latched),
                         cmd_span * 180.0 / training::kPi, pos_spread,
                         solved.yaw * 180.0 / training::kPi);
          }
        }
        if (!latched && solved.control && !dist_jump) {
          if (is_static) {
            const double dy = std::abs(solved.yaw - prev_yaw);
            const double dp = std::abs(solved.pitch - prev_pitch);
            if (dy < 0.05 && dp < 0.05) ++stable_frames; else stable_frames = 0;
            if (stable_frames >= 10) {  // 连续 10 帧几乎不动 → 定住
              latched = true;
              latched_yaw = cmd_yaw;
              latched_pitch = devices.config.static_pitch_deg * training::kPi / 180.0;
            }
          } else {
            stable_frames = 0;
          }
        }
        // 锁存保持：一旦锁存，只要“目标方位”仍接近标定角就继续保持，
        // 不再用位置抖动判断（否则云台一动就把自己踢出锁存，陷入抖动）。
        if (latched) {
          if (!target || std::abs(bearing_deg - devices.config.static_yaw_deg) > 5.0) {
            latched = false;
            stable_frames = 0;
          }
        }

        if (set_flag) {
          // 指令已由 GT_AIM / DIRECT_YAW 等实验模式设置，不能再被伺服装配覆盖。
        } else if (latched && is_static) {
          command.control = true;
          // 静止时直接用标定角：锁存值会随伺服收敛点浮动（实测 -91.5 / -89.2 都出现过），
          // 而标定角 (-90°, 27.5°) 在仿真里稳定命中。
          command.yaw = devices.config.static_yaw_deg * training::kPi / 180.0;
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
        // 射击门控：只有瞄准误差足够小才开火，避免把“必不中”的子弹打出去。
        static const double fire_gate = [] {
          const char* e = std::getenv("FIRE_GATE");
          return e ? std::atof(e) : 1e9;
        }();
        // 速度门控：只在目标横向速度低（端点折返）时开火。
        static const double fire_vgate = [] {
          const char* e = std::getenv("FIRE_VGATE");
          return e ? std::atof(e) : 1e9;
        }();
        bool aligned = true;
        bool aligned_v = true;
        if (fire_vgate < 1e8 && target) {
          const Eigen::Vector3d vc = input->imu_q.inverse() * target->velocity;
          if (std::abs(vc.y()) > fire_vgate) aligned_v = false;
        }
        if (fire_gate < 1e8 && !armors.empty()) {
          const cv::Rect2f fb = cv::boundingRect(armors.front().corners);
          const double fcx = fb.x + fb.width * 0.5;
          const double fcy = fb.y + fb.height * 0.5;
          const double tcx = devices.config.camera_matrix[2];
          const double tcy = devices.config.camera_matrix[5];
          aligned = std::hypot(fcx - tcx, fcy - tcy) < fire_gate;
        }
        if (command.control && devices.config.allow_fire && aligned && aligned_v) command.shoot = true;

      } else {
        // 丢失目标：
        //  - 前 1 秒保持最后指令（短暂丢帧不甩云台，也不停火）；
        //  - 1~3 秒在最后方位附近 ±26° 扫描；
        //  - 超过 3 秒说明可能被转到别处，改为绕标定方位 ±45° 扫描，保证能转回来。
        ++lost_streak;
        command.control = true;
        if (lost_streak < 30) {
          command.yaw = last_cmd_yaw;
          command.pitch = devices.config.static_pitch_deg * training::kPi / 180.0;
          command.shoot = devices.config.allow_fire;
        } else {
          static double search_phase = 0.0;
          search_phase += 0.02;
          const bool far_lost = lost_streak > 90;
          const double center = far_lost
              ? devices.config.static_yaw_deg * training::kPi / 180.0
              : last_cmd_yaw;
          const double amp = far_lost ? 0.80 : 0.45;   // ±45° / ±26°
          command.shoot = false;
          command.yaw = center + amp * std::sin(search_phase);
          command.pitch = devices.config.static_pitch_deg * training::kPi / 180.0;
        }
      }

      if (std::getenv("CALIB2_LOG") != nullptr && target) {
        // 采集：PnP 相机系位置 + 同一块板的真值（云台系）
        const Eigen::Vector3d hint = input->imu_q.inverse() * target->position;
        if (const auto gt = training::io::nearestArmorInGimbal(hint)) {
          const Eigen::Vector3d tc = training::lastCameraXyz();
          std::fprintf(stderr, "[calib2] tc=(%.4f,%.4f,%.4f) gt=(%.4f,%.4f,%.4f)\n",
                       tc.x(), tc.y(), tc.z(), gt->x(), gt->y(), gt->z());
        }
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

      // ==== 输出转速限制：抹平偶发的 9~16° 跳变 ====
      // 云台能力约 86°/s，这里限到 60°/s（2°/帧@30fps），足够跟随，
      // 但不会让一次坏测量把云台甩出去。
      {
        static double last_out_yaw = 0.0;
        static bool has_last_out = false;
        static const double out_slew = [] {
          const char* e = std::getenv("OUT_SLEW");
          return e ? std::atof(e) * training::kPi / 180.0 : 2.0 * training::kPi / 180.0;
        }();
        if (!has_last_out) {
          last_out_yaw = command.yaw;
          has_last_out = true;
        }
        double d = command.yaw - last_out_yaw;
        while (d > M_PI) d -= 2.0 * M_PI;
        while (d < -M_PI) d += 2.0 * M_PI;
        command.yaw = last_out_yaw + std::clamp(d, -out_slew, out_slew);
        last_out_yaw = command.yaw;
        last_sent_cmd = command.yaw;
      }

      if (std::getenv("JUMP_LOG") != nullptr) {
        static int jl = 0;
        static double prev_cmd_jump = 0.0;
        const double cmd_deg = command.yaw * 180.0 / training::kPi;
        const double d_cmd = std::abs(cmd_deg - prev_cmd_jump);
        prev_cmd_jump = cmd_deg;
        if (++jl % 3 == 0) {
          std::fprintf(stderr, "[jump] cmd=%.1f dcmd=%.2f tgt=%d ctrl=%d\n",
                       cmd_deg, d_cmd, target ? 1 : 0, command.control ? 1 : 0);
        }
      }

      // 记录最近一次有效指令方位，用于丢失后的搜索中心。
      if (target) {
        lost_streak = 0;
        if (command.control) last_cmd_yaw = command.yaw;
      }

      if (std::getenv("LOSS_LOG") != nullptr) {
        static int ll = 0;
        if (++ll % 2 == 0) {
          double bx = -1, by = -1;
          if (!armors.empty()) {
            const cv::Rect2f r = cv::boundingRect(armors.front().corners);
            bx = r.x + r.width * 0.5;
            by = r.y + r.height * 0.5;
          }
          std::fprintf(stderr, "[loss] n=%zu tgt=%d box=(%.0f,%.0f) w=%d h=%d\n",
                       armors.size(), target ? 1 : 0, bx, by,
                       input->image.cols, input->image.rows);
        }
      }
      if (std::getenv("MEAW_LOG") != nullptr && target) {
        static int mw = 0;
        const Eigen::Matrix3d rot = input->imu_q.toRotationMatrix();
        const double gyaw = std::atan2(rot(1, 0), rot(0, 0));
        std::optional<Eigen::Vector3d> gtm;
        if (!armors.empty()) {
          const double fx = devices.config.camera_matrix[0];
          const double fy = devices.config.camera_matrix[4];
          const double cx0 = devices.config.camera_matrix[2];
          const double cy0 = devices.config.camera_matrix[5];
          const Eigen::Matrix3d Rcg = calibration.camera_to_gimbal;
          const Eigen::Vector3d tcg = calibration.camera_to_gimbal_translation;
          const cv::Rect2f r0 = cv::boundingRect(armors.front().corners);
          const double bu = r0.x + r0.width * 0.5, bv = r0.y + r0.height * 0.5;
          double best_px = 40.0;
          for (const auto& g : training::io::allArmorsInGimbal()) {
            if (g.norm() > 6.0) continue;
            const Eigen::Vector3d pc = Rcg.transpose() * (g - tcg);
            if (pc.z() <= 0.1) continue;
            const double u = fx * pc.x() / pc.z() + cx0;
            const double v = fy * pc.y() / pc.z() + cy0;
            const double d = std::hypot(u - bu, v - bv);
            if (d < best_px) { best_px = d; gtm = g; }
          }
        }
        if (auto gt = gtm; gt) {
          if (++mw % 5 == 0) {
            std::fprintf(stderr, "[meaw] meas=%.2f gimbal=%.2f gt_world=%.2f rel=%.2f\n",
                         training::lastMeasuredWorldYaw() * 180.0 / training::kPi,
                         gyaw * 180.0 / training::kPi,
                         (gyaw + std::atan2(gt->y(), gt->x())) * 180.0 / training::kPi,
                         std::atan2(gt->y(), gt->x()) * 180.0 / training::kPi);
          }
        }
      }
      if (std::getenv("AIMSTAT_LOG") != nullptr) {
        static int st = 0;
        const Eigen::Matrix3d rot = input->imu_q.toRotationMatrix();
        const double gyaw = std::atan2(rot(1, 0), rot(0, 0));
        if (!target) { /* skip */ }
        else {
        std::optional<Eigen::Vector3d> gtm;
        if (!armors.empty()) {
          const double fx = devices.config.camera_matrix[0];
          const double fy = devices.config.camera_matrix[4];
          const double cx0 = devices.config.camera_matrix[2];
          const double cy0 = devices.config.camera_matrix[5];
          const Eigen::Matrix3d Rcg = calibration.camera_to_gimbal;
          const Eigen::Vector3d tcg = calibration.camera_to_gimbal_translation;
          const cv::Rect2f r0 = cv::boundingRect(armors.front().corners);
          const double bu = r0.x + r0.width * 0.5, bv = r0.y + r0.height * 0.5;
          double best_px = 40.0;
          for (const auto& g : training::io::allArmorsInGimbal()) {
            if (g.norm() > 6.0) continue;
            const Eigen::Vector3d pc = Rcg.transpose() * (g - tcg);
            if (pc.z() <= 0.1) continue;
            const double u = fx * pc.x() / pc.z() + cx0;
            const double v = fy * pc.y() / pc.z() + cy0;
            const double d = std::hypot(u - bu, v - bv);
            if (d < best_px) { best_px = d; gtm = g; }
          }
        }
        if (auto gt = gtm; gt) {
          if (++st % 3 == 0) {
            const double gt_yaw = std::atan2(gt->y(), gt->x());
            const double cmd_yaw_now = command.yaw;
            std::fprintf(stderr, "[stat] g=%.4f gt=%.4f cmd=%.4f e_aim=%.4f\n",
                         gyaw, gt_yaw, cmd_yaw_now, gyaw - gt_yaw);
          }
        }
        }
      }
      if (std::getenv("GIM_LOG") != nullptr) {
        static int gl = 0;
        static double prev_imu = 0.0;
        static double prev_t = 0.0;
        const Eigen::Matrix3d rot = input->imu_q.toRotationMatrix();
        const double imu_d = std::atan2(rot(1, 0), rot(0, 0)) * 180.0 / training::kPi;
        const double t_now = std::chrono::duration<double>(
            input->timestamp.time_since_epoch()).count();
        double vel = 0.0;
        if (prev_t > 0.0) {
          double dt = std::clamp(t_now - prev_t, 1e-3, 0.2);
          vel = (imu_d - prev_imu) / dt;
        }
        prev_imu = imu_d;
        prev_t = t_now;
        if (++gl % 2 == 0) {
          std::fprintf(stderr, "[gim] cmd=%.2f imu=%.2f vel=%.1f\n",
                       command.yaw * 180.0 / training::kPi, imu_d, vel);
        }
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
