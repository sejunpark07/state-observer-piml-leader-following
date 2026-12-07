<div align="center">

# State Observer-Based Physics-Informed Machine Learning<br>for Leader-Following Tracking Control

**Recovering an unknown leader's velocity from the error state with a physics-informed network, then using it as feed-forward**

[![ISA Transactions](https://img.shields.io/badge/ISA%20Transactions-vol.146%20(2024)-1f6feb)](https://doi.org/10.1016/j.isatra.2024.01.001)
![JCR](https://img.shields.io/badge/JCR-Top%205%25-0d9488)
![Robots](https://img.shields.io/badge/robots-TurtleBot3%20×2%20(ROS)-6b7280)
![Stack](https://img.shields.io/badge/PyTorch%20%7C%20ROS%20Noetic%20%7C%20LMI-informational)

<img src="assets/leader_following_sim.gif" width="86%" alt="Closed-loop comparison: feedback only vs proposed">

<sub>Leader starts at (2.5, 1.5) m, follower at the origin (≈2.9 m apart). <b>Left:</b> the follower doesn't know the leader's velocity and keeps a steady-state error. <b>Right:</b> the follower estimates it with the state observer-based PIML and closes the gap in about 2 s.</sub>

</div>

---

## TL;DR

In leader–follower formation the follower controller needs the **leader's velocity** as a feed-forward term, but under limited communication it can't be measured. Classical fixes (EKF, cameras) suffer from delay or field-of-view limits.

This work learns the **dynamics of the tracking-error system directly from data** with a *Physics-Informed Machine Learning* (PIML) model. The key idea: instead of the raw kinematic error equation, the network is constrained by a **robust state observer's** dynamics. That makes training fast and stable. From the learned state and its time derivative, the time-varying leader velocity is recovered and plugged into a **parameter-dependent (gain-scheduled) $H_2$ controller**.

| | Conventional NN (MLP) | Conventional PIML | **State observer-based PIML** |
|---|---|---|---|
| Physics residual $F(t)$ | – | $\dot{\hat z}-A\hat z-Bu$ | $\dot{\hat z}-A\hat z-Bu-LC(z-\hat z)$ |
| Loss after 1000 epochs | ≈ 2.5 | < 1 | **< 10⁻³** |

---

## Framework

```mermaid
flowchart TB
    S["Leader–follower<br/>error system z(t)"] -- "output y = Cz" --> O["Robust error-state<br/>observer  ẑₒ(t)"]
    S -. "training data" .-> P
    O --> P["State observer-based PIML<br/>NN(t, z(0), ẑₒ(t))"]
    P -- "ẑ(t), dẑ/dt (autograd)" --> E["Time-varying parameter<br/>estimation  min‖E(α)‖²"]
    E -- "α(t) → v̂_L(t)" --> K["Parameter-dependent controller<br/>u_F = K(α)z + [v̂_L, ŵ_L]ᵀ"]
    K --> S
```

<p align="center"><img src="assets/framework_block_diagram.png" width="72%" alt="Block diagram"></p>

---

## Method

### 1. Leader–follower error system

Unicycle kinematics $\dot x=v\cos\theta,\ \dot y=v\sin\theta,\ \dot\theta=w$. Expressing the leader pose in the follower frame and linearizing at the origin:

```math
\dot z=\begin{bmatrix}\dot x_e\\ \dot y_e\\ \dot\theta_e\end{bmatrix}
=\begin{bmatrix} v_L + w_F y_e - v_F\\ v_L\theta_e - w_F x_e\\ w_L - w_F\end{bmatrix}
```

The unknown leader speed is bounded, so it is written as a convex combination with a **time-varying parameter** $\alpha(t)\in[0,1]$. That turns the system into a polytopic LPV model:

```math
v_L(\alpha)=\alpha(t)\,\bar v_L+(1-\alpha(t))\,\underline v_L,\qquad
\dot z = A(\alpha)z + B\,u(\alpha),\quad A(\alpha)=\alpha A_1+(1-\alpha)A_2
```

### 2. Robust error-state observer (Theorem 1)

```math
\dot{\hat z}_o = A\hat z_o + Bu + LC(z-\hat z_o) + g(\hat z_o),\qquad \lVert g(\hat z_o)\rVert\le\delta\lVert\hat z_o\rVert
```

The observer gain $L$ and the vertex gains $K_1,K_2$ come from one set of LMIs, which guarantees exponential stability and observability. They also give an explicit **bound on the PIML learning error** $\delta<\lambda_{\min}(\rho I)/2\lambda_{\max}(\mathrm{diag}(P,R))$ under which the closed loop stays stable.

### 3. State observer-based PIML

An RNN + MLP maps $(t,\ z(0),\ \hat z_o(t))\mapsto\hat z(t)$. Automatic differentiation gives $\dot{\hat z}(t)$. Training minimizes a data term plus an **observer-dynamics physics residual**:

```math
\mathcal L(\theta)=\underbrace{\tfrac1N\sum\lVert z_{\text{data}}-\hat z\rVert^2}_{\text{data}}
+\underbrace{\tfrac1N\sum\lVert F(t)\rVert^2}_{\text{physics}},\qquad
F(t)=\dot{\hat z}-A\hat z-Bu-LC(z-\hat z)
```

<p align="center"><img src="assets/so_piml_architecture.png" width="72%" alt="SO-PIML architecture"></p>

### 4. Time-varying parameter estimation (Algorithm 1)

With $\hat z,\dot{\hat z}$ from the network, the ODE residual is linear in the estimation error $\alpha_e=\alpha-\alpha^{\star}$:

```math
E(\alpha)=(\alpha A_1+(1-\alpha)A_2)\hat z+Bu(\alpha)-\dot{\hat z}
\;\;\xrightarrow{\;t\to\infty\;}\;\;
\alpha_e(t)\Big[(A_1-A_2)\hat z+B(u_2-u_1)\Big]
```

So $\alpha^{\star}(t)=\arg\min_{\alpha}\lVert E(\alpha)\rVert^2$, solved by a grid search over $\alpha_j=jh$ at every time step.

### 5. Parameter-dependent controller

```math
u_F(t)=\big(\alpha(t)K_1+(1-\alpha(t))K_2\big)\hat z(t)+\begin{bmatrix}\alpha(t)\bar v_L+(1-\alpha(t))\underline v_L\\ w_F+\dot{\hat\theta}_e(t)\end{bmatrix}
```

---

## Results

### Training: observer physics makes PIML converge

<p align="center"><img src="assets/loss_conventional_vs_so_piml.png" width="72%" alt="Loss curves"></p>
<p align="center"><sub>Left: conventional PIML (kinematic error equation). Right: state observer-based PIML. Both trained for 1000 epochs.</sub></p>

### Leader velocity recovered without communication

<p align="center"><img src="assets/parameter_estimation.png" width="95%" alt="Parameter estimation"></p>

After a ~3 s transient, the estimate matches the true leader speed to $|\hat\alpha-\alpha|\sim10^{-4}$.

### Closed-loop tracking

| Controller | Feed-forward | Position RMSE (5–10 s) |
|---|---|---|
| Eq. (30) feedback only $u_F=K\hat z$ | none | 0.455 m (does not converge) |
| **Eq. (29) proposed** | PIML-estimated $\hat v_L$ | **< 0.001 m** |

<sub>Numbers from <code>scripts/resimulate_closed_loop.py</code>: a re-simulation with the paper's gains and the PIML-estimated α(t) from <code>data/parameter_case1.csv</code>. Initial poses: leader (2.5, 1.5, 0), follower (0, 0, 0).</sub>

### Real-robot experiment (2 × TurtleBot3, ROS)

<p align="center"><img src="assets/leader_following_experiment.gif" width="70%" alt="TurtleBot leader-following experiment"></p>

The leader starts 1 m ahead and follows a time-varying velocity profile. The follower computes the error state in real time, estimates the leader velocity with the trained SO-PIML, and tracks it with the proposed controller. Full video: [`video/leader_following_experiment.mp4`](video/leader_following_experiment.mp4).

---

## Repository structure

```
├── piml/
│   ├── State_observer_PIML_training.py      # SO-PIML training (PyTorch)
│   ├── Parameter_estimation.py              # Algorithm 1 + closed-loop simulation
│   ├── PIML_submit.py                       # full pipeline used for the paper figures
│   ├── parameter_dependent_controller_revised.py
│   └── validation.py
├── ros_experiment/                          # ROS Noetic nodes for the TurtleBot3 experiment
│   ├── LF_controller_L.py / LF_controller_F.py   # leader / follower controllers
│   ├── controller_L.py / controller_F.py         # keyboard tele-op
│   └── Odometry.py                               # trajectory logging & plotting
├── scripts/resimulate_closed_loop.py        # lightweight re-simulation used for the GIF
├── data/parameter_{real,case1,case2,case3}.csv
├── video/leader_following_experiment.mp4
└── assets/
```

```bash
pip install torch numpy matplotlib
python scripts/resimulate_closed_loop.py      # prints tracking errors for Eq.(30) vs Eq.(29)
python piml/State_observer_PIML_training.py   # train SO-PIML from scratch
```

---

## Citation

```bibtex
@article{park2024state,
  title   = {State Observer-Based Physics-Informed Machine Learning for Leader-Following Tracking Control of Mobile Robot},
  author  = {Park, Sejun and Lee, Sangmoon},
  journal = {ISA Transactions},
  volume  = {146},
  pages   = {582--591},
  year    = {2024},
  doi     = {10.1016/j.isatra.2024.01.001}
}
```

This work is also my M.S. thesis, *Leader-Following Tracking Control of Mobile Robot Using State Observer-based Physics-Informed Machine Learning* (Kyungpook National University, 2024).

## Acknowledgements

Physical Intelligence Laboratory, Kyungpook National University (advisor: Prof. Sangmoon Lee). Supported by the National Research Foundation of Korea (NRF-2022R1A4A1023248).
