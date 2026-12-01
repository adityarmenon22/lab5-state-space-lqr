import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_continuous_are


def design_lqr(A, B, Q, R):
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    eigvals = np.linalg.eigvals(A - B @ K)
    return K, P, eigvals


def simulate_lqr_step(A, B, C, K, x_ref, t):
    n = A.shape[0]
    x = np.zeros((n, len(t)))
    u = np.zeros(len(t))
    dt = t[1] - t[0]

    for i in range(len(t) - 1):
        err = x[:, i] - x_ref
        u_val = float((-K @ err).item())
        u[i] = u_val
        dx = A @ x[:, i] + B.flatten() * u_val
        x[:, i + 1] = x[:, i] + dx * dt

    err_final = x[:, -1] - x_ref
    u[-1] = float((-K @ err_final).item())
    y = (C @ x).flatten()
    return y, x, u


def simulate_pid_step(J, b, theta_ref, kp, ki, kd, t):
    dt = t[1] - t[0]
    theta = np.zeros(len(t))
    omega = np.zeros(len(t))
    u = np.zeros(len(t))
    integral = 0.0
    prev_err = theta_ref

    for i in range(len(t) - 1):
        err = theta_ref - theta[i]
        integral += err * dt
        derivative = (err - prev_err) / dt
        u_val = kp * err + ki * integral + kd * derivative
        u[i] = u_val
        alpha = (u_val - b * omega[i]) / J
        omega[i + 1] = omega[i] + alpha * dt
        theta[i + 1] = theta[i] + omega[i + 1] * dt
        prev_err = err

    err_final = theta_ref - theta[-1]
    u[-1] = kp * err_final + ki * integral
    return theta, omega, u


def step_metrics(t, y, target):
    overshoot = max(0.0, (np.max(y) - target) / target * 100.0)
    idx_10 = np.where(y >= 0.1 * target)[0]
    idx_90 = np.where(y >= 0.9 * target)[0]
    rise_time = t[idx_90[0]] - t[idx_10[0]] if len(idx_10) > 0 and len(idx_90) > 0 else np.nan
    within_band = np.abs(y - target) <= 0.02 * target
    settling_time = np.nan
    for i in range(len(t)):
        if np.all(within_band[i:]):
            settling_time = t[i]
            break
    return rise_time, settling_time, overshoot


def main():
    os.makedirs("outputs", exist_ok=True)

    J = 0.02
    b = 0.05

    A = np.array([[0.0, 1.0], [0.0, -b / J]])
    B = np.array([[0.0], [1.0 / J]])
    C = np.array([[1.0, 0.0]])
    D = np.array([[0.0]])

    C_mat = np.hstack((B, A @ B))
    rank_c = np.linalg.matrix_rank(C_mat)
    det_c = np.linalg.det(C_mat)
    open_loop_eigs = np.linalg.eigvals(A)

    Q = np.diag([10.0, 0.2])
    R = np.array([[1.0]])
    K, P, lqr_eigs = design_lqr(A, B, Q, R)

    t = np.linspace(0.0, 4.0, 4001)
    theta_ref = 1.0
    x_ref = np.array([theta_ref, 0.0])

    y_lqr, x_lqr, u_lqr = simulate_lqr_step(A, B, C, K, x_ref, t)
    y_pid, _, u_pid = simulate_pid_step(J, b, theta_ref, kp=3.2, ki=1.2, kd=0.25, t=t)

    lqr_rt, lqr_st, lqr_os = step_metrics(t, y_lqr, theta_ref)
    pid_rt, pid_st, pid_os = step_metrics(t, y_pid, theta_ref)

    lqr_energy = np.trapezoid(u_lqr**2, t)
    pid_energy = np.trapezoid(u_pid**2, t)
    lqr_peak_u = np.max(np.abs(u_lqr))
    pid_peak_u = np.max(np.abs(u_pid))

    print("=== SYSTEM & CONTROLLABILITY ===")
    print(f"A =\n{A}")
    print(f"B =\n{B}")
    print(f"Controllability Matrix =\n{C_mat}")
    print(f"Rank: {rank_c}, Determinant: {det_c:.2f}")
    print(f"Open-loop Eigenvalues: {open_loop_eigs}")

    print("\n=== LQR DESIGN ===")
    print(f"Q =\n{Q}")
    print(f"R =\n{R}")
    print(f"Riccati Solution P =\n{P}")
    print(f"Optimal Gain K: {K}")
    print(f"Closed-loop Eigenvalues: {lqr_eigs}")

    print("\n=== PERFORMANCE & CONTROL EFFORT ===")
    print(f"LQR -> Rise Time: {lqr_rt:.3f} s | Settling Time: {lqr_st:.3f} s | Overshoot: {lqr_os:.2f}% | Peak |u|: {lqr_peak_u:.3f} Nm | Energy: {lqr_energy:.4f}")
    print(f"PID -> Rise Time: {pid_rt:.3f} s | Settling Time: {pid_st:.3f} s | Overshoot: {pid_os:.2f}% | Peak |u|: {pid_peak_u:.3f} Nm | Energy: {pid_energy:.4f}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(t, y_lqr, linewidth=2, label="LQR Angle (rad)")
    ax1.plot(t, y_pid, "--", linewidth=2, label="PID Angle (rad)")
    ax1.axhline(theta_ref, color="gray", linestyle=":", label="Reference (1.0 rad)")
    ax1.set_ylabel("Joint Angle (rad)")
    ax1.set_title("Torque-Driven Robotic Joint: LQR vs PID Step Response")
    ax1.legend()
    ax1.grid(True, alpha=0.4)

    ax2.plot(t, u_lqr, linewidth=2, label="LQR Torque (Nm)")
    ax2.plot(t, u_pid, "--", linewidth=2, label="PID Torque (Nm)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Control Torque (Nm)")
    ax2.legend()
    ax2.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig("outputs/lqr_vs_pid.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()