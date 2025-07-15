#include <iostream>
#include <vector>
#include <Eigen/Dense>
#include <stdexcept>
#include <cmath>

class CannonballEstimator
{
public:
  /**
   * State vector: [x_launch, v_launch, t_launch, theta_launch]
   * Measurements: [x, y, t]
   */
  CannonballEstimator() = default;

  /**
   * Initialize with guesses for x_launch, v_launch, t_launch, theta_launch.
   */
  void init(double x_launch_guess, double v_launch_guess, double t_launch_guess, double theta_launch_guess, bool debugOption = false)
  {
    x_hat.resize(4);
    x_hat << x_launch_guess, v_launch_guess, t_launch_guess, theta_launch_guess;
    initialized = true;
    debug = debugOption;
  }

  /**
   * Update the estimate given a batch of measurements [x, y, t].
   * Uses nonlinear least squares (Gauss-Newton).
   */
  void update(const std::vector<Eigen::Vector3d> &measurements)
  {
    if (!initialized)
      throw std::runtime_error("Estimator not initialized!");

    size_t n = measurements.size();

    double x_launch_pseudo_weight = 1e-2;
    double v_launch_pseudo_weight = 1;
    double x_launch_upper = 10.0; // Just require x_launch < 10
    double v_launch_prior = 1.0;  // Just require v_launch > 0

    // 2*n real residuals + 2 pseudo-observation
    Eigen::VectorXd w(2 * n + 2);
    Eigen::MatrixXd A(2 * n + 2, 4);

    double x_launch = x_hat(0);
    double v_launch = x_hat(1);
    double t_launch = x_hat(2);
    double theta_launch = x_hat(3);

    debugPrint("Design Matrix (Jacobian) rows:\n");
    for (size_t i = 0; i < n; ++i)
    {
      double x_meas = measurements[i](0);
      double y_meas = measurements[i](1);
      double t_meas = measurements[i](2);

      double tau = t_meas - t_launch;
      double cos_theta = std::cos(theta_launch);
      double sin_theta = std::sin(theta_launch);
      double gravity_effect = -0.5 * g * tau * tau;

      debugPrint("tau = ", tau, ", cos(theta) = ", cos_theta, ", sin(theta) = ", sin_theta, ", gravity_effect = ", gravity_effect, "\n");

      double x_pred = x_launch + v_launch * cos_theta * tau;
      double y_pred = v_launch * sin_theta * tau + gravity_effect;

      // Residuals
      w(2 * i) = x_pred - x_meas;
      w(2 * i + 1) = y_pred - y_meas;
      w(2 * n) = v_launch_pseudo_weight * (v_launch - v_launch_prior);
      w(2 * n + 1) = x_launch_pseudo_weight * (x_launch - x_launch_upper);

      debugPrint("\nMeasurement ", i, ": x_meas = ", x_meas, ", y_meas = ", y_meas, ", t_meas = ", t_meas, "\n");
      debugPrint("Prediction  ", i, ": x_pred = ", x_pred, ", y_pred = ", y_pred, "\n");

      // Jacobian for x
      A(2 * i, 0) = 1.0;                         // dx/dx_launch
      A(2 * i, 1) = cos_theta * tau;             // dx/dv_launch
      A(2 * i, 2) = -v_launch * cos_theta;       // dx/dt_launch
      A(2 * i, 3) = -v_launch * sin_theta * tau; // dx/dtheta_launch

      // Jacobian for y
      A(2 * i + 1, 0) = 0.0;                             // dy/dx_launch
      A(2 * i + 1, 1) = sin_theta * tau;                 // dy/dv_launch
      A(2 * i + 1, 2) = -v_launch * sin_theta + g * tau; // dy/dt_launch
      A(2 * i + 1, 3) = v_launch * cos_theta * tau;      // dy/dtheta_launch

      debugPrint("\nA Row ", 2 * i, ":   ", A.row(2 * i), "\n");
      debugPrint("A Row ", 2 * i + 1, ": ", A.row(2 * i + 1), "\n");
    }

    A.row(2 * n + 1).setZero();
    A(2 * n + 1, 0) = x_launch_pseudo_weight; // Only affects x_launch.  Which is the first column
    A.row(2 * n).setZero();
    A(2 * n, 1) = v_launch_pseudo_weight; // Only affects v_launch. Which is the second column

    // Gauss-Newton step: dx = (A^T A)^{-1} A^T w
    Eigen::MatrixXd H = A.transpose() * A;
    Eigen::MatrixXd cx = H.inverse();
    Eigen::VectorXd dx = cx * A.transpose() * w;

    debugPrint("\nResidual vector w: ", w.transpose(), "\n");
    debugPrint("Delta: ", dx.transpose(), "\n");
    debugPrint("Covariance: ", cx.transpose(), "\n");
    debugPrint("-----------------------\n");

    x_hat -= dx;
  }

  /**
   * Return current state estimate: [x_launch, v_launch, t_launch, theta_launch]
   */
  Eigen::Vector4d
  state() const
  {
    return x_hat;
  }

private:
  // Estimated state: [x_launch, v_launch, t_launch, theta_launch]
  Eigen::Vector4d x_hat;

  // Gravity constant
  double g = 9.81;

  bool debug = false;
  bool initialized = false;

  template <typename... Args>
  void debugPrint(Args &&...args) const
  {
    if (debug)
    {
      (std::cout << ... << args);
    }
  }
};

int main()
{
  const int max_iterations = 1;

  // Initial guess for [x_launch, v_launch, t_launch, theta_launch]
  double x_launch_guess = 10.0;
  double v_launch_guess = 10;
  double t_launch_guess = 10.0;
  double theta_launch_guess = 0.5; // radians

  CannonballEstimator estimator;
  estimator.init(x_launch_guess, v_launch_guess, t_launch_guess, theta_launch_guess, false);

  // Example measurements: [x, y, t]
  std::vector<Eigen::Vector3d> measurements = {
      {10.0, 25.1, 6.0},
      {15.0, 40.4, 7.0},
      {25.0, 41.6, 9.0},
      {30.0, 27.5, 10.0}};

  std::cout << "Initial state: " << estimator.state().transpose() << "\n\n";

  for (int i = 0; i < max_iterations; ++i)
  {
    estimator.update(measurements);
    Eigen::Vector4d est = estimator.state();
    std::cout << "Iteration " << i + 1 << ": Estimated state = [\n"
              << "x_launch: " << est(0) << ",\n"
              << "v_launch: " << est(1) << ",\n"
              << "t_launch: " << est(2) << ",\n"
              << "theta_launch: " << est(3) << "]\n\n";
  }

  Eigen::Vector4d final_est = estimator.state();
  std::cout << "Final estimated state after " << max_iterations << " iterations: [\n"
            << "x_launch: " << final_est(0) << ",\n"
            << "v_launch: " << final_est(1) << ",\n"
            << "t_launch: " << final_est(2) << ",\n"
            << "theta_launch: " << final_est(3) << "]\n\n";

  return 0;
}
