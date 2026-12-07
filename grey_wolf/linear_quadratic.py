import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ==========================================
# 1. System Definition (Mass-Spring-Damper)
# ==========================================
m = 1.0   # Mass (kg)
k = 2.0   # Spring constant (N/m)
b = 0.5   # Damping coefficient (N*s/m)

# State-space matrices: x_dot = A*x + B*u
# States: x1 = position, x2 = velocity
A = np.array([[0.0, 1.0],
              [-k/m, -b/m]])
B = np.array([[0.0],
              [1.0/m]])

# Simulation parameters
t_span = (0, 10)
t_eval = np.linspace(0, 10, 500)
x0 = np.array([1.0, 0.0])  # Initial displacement = 1m, initial velocity = 0 m/s


# ==========================================
# 2. LQR Objective (Fitness) Function
# ==========================================
def lqr_fitness(params):
    """
    Evaluates a candidate solution [q1, q2, r1] by solving the LQR problem
    and computing a combined ITAE + control effort cost.
    """
    q1, q2, r1 = params
    
    # Construct weighting matrices Q and R
    Q = np.diag([q1, q2])
    R = np.array([[r1]])
    
    try:
        # Solve Continuous Algebraic Riccati Equation (CARE)
        P = solve_continuous_are(A, B, Q, R)
        # Compute optimal state feedback gain matrix K
        K = np.linalg.inv(R) @ B.T @ P
    except Exception:
        # Penalize heavily if Riccati equation fails to converge
        return 1e10

    # Closed-loop dynamics: x_dot = (A - B*K)*x
    A_cl = A - B @ K
    
    def closed_loop_ode(t, x):
        return A_cl @ x

    sol = solve_ivp(closed_loop_ode, t_span, x0, t_eval=t_eval, method='RK45')
    
    if not sol.success:
        return 1e10

    x1 = sol.y[0]  # Position error (target is 0)
    x2 = sol.y[1]  # Velocity error (target is 0)
    
    # Calculate control input u = -K*x over time
    u = -(K @ sol.y).flatten()
    
    # Performance index: ITAE (Integral of Time-weighted Absolute Error) + Control Effort
    dt = t_eval[1] - t_eval[0]
    itae = np.sum(t_eval * (np.abs(x1) + 0.1 * np.abs(x2))) * dt
    control_effort = np.sum(u**2) * dt
    
    # Weighted cost (adjust 0.01 to prioritize lower energy vs. faster settling)
    return itae + 0.01 * control_effort


# ==========================================
# 3. Grey Wolf Optimizer (GWO)
# ==========================================
def grey_wolf_optimizer(obj_func, lb, ub, num_wolves=15, max_iter=30, seed=42):
    rng = np.random.default_rng(seed)
    dim = len(lb)
    
    # Initialize wolf positions randomly within bounds
    positions = rng.uniform(low=lb, high=ub, size=(num_wolves, dim))
    
    # Initialize Alpha, Beta, and Delta wolves
    alpha_pos = np.zeros(dim)
    alpha_score = float("inf")
    
    beta_pos = np.zeros(dim)
    beta_score = float("inf")
    
    delta_pos = np.zeros(dim)
    delta_score = float("inf")
    
    convergence_curve = np.zeros(max_iter)
    
    for l in range(max_iter):
        # Evaluate fitness for each wolf
        for i in range(num_wolves):
            # Enforce search space boundaries
            positions[i] = np.clip(positions[i], lb, ub)
            fitness = obj_func(positions[i])
            
            # Update Alpha, Beta, and Delta
            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, positions[i].copy()
        
        # Linearly decrease parameter 'a' from 2 to 0
        a = 2.0 - l * (2.0 / max_iter)
        
        # Update positions of all wolves
        for i in range(num_wolves):
            for j in range(dim):
                # Alpha guidance
                r1, r2 = rng.random(), rng.random()
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
                X1 = alpha_pos[j] - A1 * D_alpha
                
                # Beta guidance
                r1, r2 = rng.random(), rng.random()
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                X2 = beta_pos[j] - A2 * D_beta
                
                # Delta guidance
                r1, r2 = rng.random(), rng.random()
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                X3 = delta_pos[j] - A3 * D_delta
                
                # Average position update
                positions[i, j] = (X1 + X2 + X3) / 3.0
                
        convergence_curve[l] = alpha_score
        print(f"Iteration {l+1:02d}/{max_iter} | Best Cost: {alpha_score:.4f}")
        
    return alpha_pos, alpha_score, convergence_curve


# ==========================================
# 4. Run Optimization & Compare Results
# ==========================================
if __name__ == "__main__":
    # Search bounds for [q1, q2, r1] (must remain strictly positive)
    lower_bounds = np.array([0.1, 0.1, 0.01])
    upper_bounds = np.array([100.0, 50.0, 10.0])
    
    print("Optimizing LQR parameters using Grey Wolf Optimization...\n")
    best_params, best_cost, curve = grey_wolf_optimizer(
        obj_func=lqr_fitness,
        lb=lower_bounds,
        ub=upper_bounds,
        num_wolves=15,
        max_iter=30
    )
    
    q1_opt, q2_opt, r1_opt = best_params
    Q_opt = np.diag([q1_opt, q2_opt])
    R_opt = np.array([[r1_opt]])
    P_opt = solve_continuous_are(A, B, Q_opt, R_opt)
    K_opt = np.linalg.inv(R_opt) @ B.T @ P_opt
    
    print("\n--- Optimization Results ---")
    print(f"Optimal Q diag : [{q1_opt:.4f}, {q2_opt:.4f}]")
    print(f"Optimal R      : [{r1_opt:.4f}]")
    print(f"Optimal Gain K : {K_opt.flatten()}")
    print(f"Final Cost     : {best_cost:.4f}")

    # Simulate standard un-tuned LQR (Q = I, R = I) vs. GWO-LQR
    P_std = solve_continuous_are(A, B, np.eye(2), np.eye(1))
    K_std = B.T @ P_std
    
    sol_std = solve_ivp(lambda t, x: (A - B @ K_std) @ x, t_span, x0, t_eval=t_eval)
    sol_opt = solve_ivp(lambda t, x: (A - B @ K_opt) @ x, t_span, x0, t_eval=t_eval)

    # Plot step/initial condition response and convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    
    ax1.plot(t_eval, sol_std.y[0], '--', label='Standard LQR (Q=I, R=I)')
    ax1.plot(t_eval, sol_opt.y[0], '-', linewidth=2, label='GWO-Tuned LQR')
    ax1.set_title('Position Response ($x_1$)')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Position (m)')
    ax1.grid(True)
    ax1.legend()
    
    ax2.plot(range(1, len(curve) + 1), curve, 'o-', color='darkgreen')
    ax2.set_title('GWO Convergence Curve')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Objective Cost')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()
