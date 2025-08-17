#include <iostream>
#include <vector>
#include <Eigen/Dense>
#include <stdexcept>
#include <cmath>

// CircuitEstimator: Estimate R1 and R2 from current measurements with varying R3
class CircuitEstimator
{
public:
  /**
   * State vector: [R1, R2]
   * Measurements: [R3, I_measured]
   * V: known constant voltage
   */
  CircuitEstimator(double voltage) : V(voltage) {}

  void init(double R1_guess, double R2_guess, bool debugOption = false)
  {
    x_hat.resize(2);
    x_hat << R1_guess, R2_guess;
    initialized = true;
    debug = debugOption;
  }

  // Each measurement: [R3, I_measured]
  void update(const std::vector<Eigen::Vector2d> &measurements)
  {
    if (!initialized)
      throw std::runtime_error("Estimator not initialized!");

    size_t n = measurements.size();
    Eigen::VectorXd w(n);
    Eigen::MatrixXd A(n, 2);

    double R1 = x_hat(0);
    double R2 = x_hat(1);

    for (size_t i = 0; i < n; ++i)
    {
      double R3 = measurements[i](0);
      double I_meas = measurements[i](1);
      double RT = R1 + 1.0 / (1.0 / R2 + 1.0 / R3);

      double I_pred = V / RT;
      w(i) = I_pred - I_meas;

      // Correct derivatives
      double denom = R3 * (R1 + R2) + R1 * R2; // [k(x + y) + x y]
      double dF_dR1 = -V * R3 * R3 / (denom * denom); // -k^2 v / [denom]^2
      double dF_dR2 = -V / std::pow((R3 * R1) / (R3 + R1) + R2, 2); // -v / [ (k x)/(k + x) + y ]^2

      A(i, 0) = dF_dR1;
      A(i, 1) = dF_dR2;

      if (debug)
      {
        std::cout << "Meas " << i << ": R3=" << R3 << ", I_meas=" << I_meas
                  << ", I_pred=" << I_pred << ", RT=" << RT << "\n";
        std::cout << "Jacobian: [" << A(i, 0) << ", " << A(i, 1) << "]\n";
      }
    }

    // Gauss-Newton step
    Eigen::MatrixXd H = A.transpose() * A;
    Eigen::MatrixXd cx = H.inverse();
    Eigen::VectorXd dx = cx * A.transpose() * w;
    if (debug)
    {
      std::cout << "Residual vector w: " << w.transpose() << "\n";
      std::cout << "Delta: " << dx.transpose() << "\n";
      std::cout << "Covariance: " << cx.transpose() << "\n";
      std::cout << "-----------------------\n";
    }
    x_hat -= dx;
  }

  Eigen::Vector2d state() const { return x_hat; }

private:
  Eigen::Vector2d x_hat;
  double V;
  bool debug = false;
  bool initialized = false;
};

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
  // Example usage of CircuitEstimator
  double V = 50.0; // 10V supply
  CircuitEstimator circ_est(V);
  double R1_guess = 4;
  double R2_guess = 4;
  circ_est.init(R1_guess, R2_guess, false); // debug off

  // Example measurements: [R3, I_measured]
  std::vector<Eigen::Vector2d> circ_measurements = {
      {4.0, 25.0},
      {8.0,  22.05},
      {2, 30.0}};

  std::cout << "Initial state: " << circ_est.state().transpose() << "\n\n";
  const int circ_iterations = 10;

  for (int i = 0; i < circ_iterations; ++i)
  {
    circ_est.update(circ_measurements);
    Eigen::Vector2d est = circ_est.state();
    std::cout << "Iteration " << i + 1 << ": Estimated state = [R1: " << est(0) << ", R2: " << est(1) << "]\n";
  }

  Eigen::Vector2d final_est = circ_est.state();
  std::cout << "Final estimated state after " << circ_iterations << " iterations: [R1: " << final_est(0) << ", R2: " << final_est(1) << "]\n\n";
  return 0;
}
