from joblib import Parallel, delayed
import numpy as np


# 1. Define the Objective Function (Expensive evaluation on a Large Dataset)
def evaluate_fitness(weights, X, y):
  """Mean Squared Error (MSE) loss on a large dataset.

  Lower fitness = better solution.
  """
  predictions = X @ weights
  mse = np.mean((predictions - y) ** 2)
  return mse


# 2. Helper to get Von Neumann neighborhood (Top, Bottom, Left, Right + Self)
def get_neighbors(row, col, grid_rows, grid_cols):
  neighbors = [
      (row, col),  # Self
      ((row - 1) % grid_rows, col),  # North (wrap-around)
      ((row + 1) % grid_rows, col),  # South
      (row, (col - 1) % grid_cols),  # West
      (row, (col + 1) % grid_cols),  # East
  ]
  return neighbors


# 3. Main Parallel Cellular Optimization Algorithm
def parallel_cellular_optimization(
    X, y, grid_size=(6, 6), max_iter=30, mutation_rate=0.1, n_jobs=-1
):
  n_samples, n_features = X.shape
  rows, cols = grid_size

  # Initialize a 2D grid of candidate solutions (cells)
  grid = np.random.uniform(-5, 5, size=(rows, cols, n_features))
  fitness_grid = np.full((rows, cols), np.inf)

  history = []

  print(
      f"Starting PCO on dataset ({n_samples} rows, {n_features} features) with"
      f" {rows}x{cols} grid..."
  )

  for iteration in range(max_iter):
    # --- PARALLEL STEP: Evaluate all cells simultaneously across CPU cores ---
    flat_cells = grid.reshape(-1, n_features)
    flat_fitness = Parallel(n_jobs=n_jobs)(
        delayed(evaluate_fitness)(cell, X, y) for cell in flat_cells
    )
    fitness_grid = np.array(flat_fitness).reshape(rows, cols)

    # Track global best for logging
    best_idx = np.unravel_index(np.argmin(fitness_grid), fitness_grid.shape)
    best_fitness = fitness_grid[best_idx]
    history.append(best_fitness)

    if iteration % 5 == 0 or iteration == max_iter - 1:
      print(
          f"Iteration {iteration:02d} | Best MSE Loss: {best_fitness:.6f} | Best"
          f" Cell: {best_idx}"
      )

    # --- LOCAL INTERACTION STEP: Update cells based ONLY on neighbors ---
    new_grid = np.copy(grid)
    for r in range(rows):
      for c in range(cols):
        neighbors = get_neighbors(r, c, rows, cols)

        # Find the best neighbor in the local neighborhood
        best_neighbor_pos = min(neighbors, key=lambda pos: fitness_grid[pos])
        best_neighbor = grid[best_neighbor_pos]

        # Crossover / Attraction toward the best local neighbor
        alpha = np.random.uniform(0.3, 0.8)
        child = alpha * best_neighbor + (1 - alpha) * grid[r, c]

        # Mutation (for exploration)
        if np.random.rand() < mutation_rate:
          child += np.random.normal(0, 0.2, size=n_features)

        new_grid[r, c] = child

    grid = new_grid

  # Return the best solution found across the entire grid
  final_best_idx = np.unravel_index(np.argmin(fitness_grid), fitness_grid.shape)
  return grid[final_best_idx], fitness_grid[final_best_idx], history


# ==========================================
# Example Execution on a Large Dataset
# ==========================================
if __name__ == "__main__":
  np.random.seed(42)

  # Generate a large dataset: 500,000 samples, 20 features
  N_SAMPLES = 500_000
  N_FEATURES = 20

  X_large = np.random.randn(N_SAMPLES, N_FEATURES)
  true_weights = np.random.uniform(-3, 3, size=N_FEATURES)
  noise = np.random.normal(0, 0.5, size=N_SAMPLES)  # Irreducible noise (var = 0.25)
  y_large = X_large @ true_weights + noise

  # Run optimization
  best_weights, final_loss, loss_history = parallel_cellular_optimization(
      X_large, y_large, grid_size=(5, 5), max_iter=25, n_jobs=-1
  )

  print("\n--- Results ---")
  print(f"Final Best MSE: {final_loss:.4f} (Theoretical minimum noise: ~0.2500)")
  print(
      f"Max Weight Error: {np.max(np.abs(best_weights - true_weights)):.4f}"
  )
