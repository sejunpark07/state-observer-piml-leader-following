"""Closed-loop re-simulation of the leader-following system (ISA Trans. 2024, Sec. 4)
using the paper's gains and the PIML-estimated parameter alpha(t) (case 1)."""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

DT, T = 0.01, 10.0
N = int(T / DT)
VMAX, VMIN = 3.0, 0.5
K1 = np.array([[2.6667, -1.6741, -2.6579], [0.4851, 2.0094, 2.1071]])
K2 = np.array([[3.5128, 1.0083, 1.0249], [2.5554, 3.4222, 5.6808]])
K = np.array([[3.0898, -0.3329, -0.8165], [1.5202, 2.7158, 3.8939]])


def delta1(t):
    # leader velocity variation used to generate the case-1 dataset (parameter_real.csv)
    return (0.5 * np.sin(2 * np.pi * (t + 2) / 6 + 1) + 0.5 * np.cos(4 * np.pi * (t + 2) / 6) + 1) / np.sqrt(t + 3)


def unicycle(q, u):
    return np.array([u[0] * np.cos(q[2]), u[0] * np.sin(q[2]), u[1]])


def rk4(q, u, h=DT):
    k1 = unicycle(q, u); k2 = unicycle(q + h / 2 * k1, u)
    k3 = unicycle(q + h / 2 * k2, u); k4 = unicycle(q + h * k3, u)
    return q + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def err(qL, qF):
    c, s = np.cos(qF[2]), np.sin(qF[2])
    d = qL - qF
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])


QL0 = (2.5, 1.5, 0.0)   # leader initial pose  [x, y, theta]
QF0 = (0.0, 0.0, 0.0)   # follower initial pose (initial distance ~2.9 m)


def run(mode, alpha_hat, qL0=QL0, qF0=QF0):
    qL = np.array(qL0, float); qF = np.array(qF0, float)
    L, F = [qL.copy()], [qF.copy()]
    for i in range(N):
        t = i * DT
        uL = np.array([1 + delta1(t), 1 - delta1(t)])
        z = err(qL, qF)
        if mode == "feedback":           # Eq. (30): unknown leader velocity
            uF = K @ z
        else:                             # Eq. (29): parameter-dependent + PIML feed-forward
            a = np.clip(alpha_hat[i], 0, 1)
            vhat = a * VMAX + (1 - a) * VMIN
            uF = (a * K1 + (1 - a) * K2) @ z + np.array([vhat, uL[1]])
        qL = rk4(qL, uL); qF = rk4(qF, uF)
        L.append(qL.copy()); F.append(qF.copy())
    return np.array(L), np.array(F)


if __name__ == "__main__":
    a_est = np.loadtxt(os.path.join(HERE, "..", "data", "parameter_case1.csv"))
    a_true = np.loadtxt(os.path.join(HERE, "..", "data", "parameter_real.csv"))
    t = np.arange(N) * DT
    a_formula = (1 + delta1(t) - VMIN) / (VMAX - VMIN)
    print("real vs formula", np.abs(a_true - a_formula).max())
    print("est vs real (t>3)", np.abs(a_est - a_true)[300:].mean())
    for m in ["feedback", "proposed"]:
        L, F = run(m, a_est)
        e = np.linalg.norm(L[:, :2] - F[:, :2], axis=1)
        print(m, "err@5s", e[500], "err@10s", e[-1], "max", e.max())
