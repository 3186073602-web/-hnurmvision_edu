// 兼容层：提供 main 用到的 lesson04 附加接口。
// 当 lesson04_tracking.cpp 使用“原始版本”时（不带这些接口），
// 由本文件提供默认实现，保证链接通过；实验开关在原始版本下无效。
#include "lessons.hpp"

namespace training {
namespace {
Eigen::Vector3d g_last_camera = Eigen::Vector3d::Zero();
double g_period = 4.0;
double g_yaw = 0.0;
double g_yaw_t = 0.0;
double g_omega = 0.0;
}  // namespace

Eigen::Vector3d lastCameraXyz() { return g_last_camera; }
double targetPeriod() { return g_period; }
void setTargetPeriod(double p) { if (p > 0.8 && p < 12.0) g_period = p; }
double lastMeasuredWorldYaw() { return g_yaw; }
double lastMeasuredWorldYawTime() { return g_yaw_t; }
double lastTargetOmega() { return g_omega; }
}  // namespace training
