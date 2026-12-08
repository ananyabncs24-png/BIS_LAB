import math
import numpy as np
from scipy.special import gamma


class ForestFireWSNCuckooSearch:

    def __init__(
        self,
        num_nodes=25,
        sensing_radius=12.0,
        area_size=100.0,
        grid_resolution=2.0,
        num_nests=20,
        pa=0.25,
        max_iter=150,
    ):
        self.num_nodes = num_nodes
        self.sensing_radius = sensing_radius
        self.area_size = area_size
        self.pa = pa  # Discovery probability (fraction of worst nests abandoned)
        self.max_iter = max_iter
        self.num_nests = num_nests

        # Discretize the forest area into target monitoring points
        grid_coords = np.arange(0, area_size + grid_resolution, grid_resolution)
        gx, gy = np.meshgrid(grid_coords, grid_coords)
        self.target_points = np.column_stack([gx.ravel(), gy.ravel()])

        # Initialize nests: shape (num_nests, num_nodes, 2)
        self.nests = np.random.uniform(
            0, self.area_size, (self.num_nests, self.num_nodes, 2)
        )
        self.fitness = np.array(
            [self.calculate_coverage(nest) for nest in self.nests]
        )

    def calculate_coverage(self, sensor_positions):
        """
        Fitness Function: Calculates the percentage of the forest grid covered
        by at least one sensor node's sensing radius.
        """
        # Compute Euclidean distance between every grid point and every sensor
        # diff shape: (num_grid_points, num_nodes, 2)
        diff = (
            self.target_points[:, np.newaxis, :]
            - sensor_positions[np.newaxis, :, :]
        )
        distances = np.linalg.norm(diff, axis=2)

        # A grid point is covered if the closest sensor is within sensing_radius
        min_distances = np.min(distances, axis=1)
        covered_points = np.sum(min_distances <= self.sensing_radius)

        coverage_ratio = covered_points / len(self.target_points)
        return coverage_ratio

    def levy_flight(self, beta=1.5):
        """Generates a step size using Mantegna's algorithm for Lévy flights."""
        sigma_u = (
            gamma(1 + beta)
            * math.sin(math.pi * beta / 2)
            / (gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
        ) ** (1 / beta)
        u = np.random.normal(0, sigma_u, size=(self.num_nodes, 2))
        v = np.random.normal(0, 1, size=(self.num_nodes, 2))
        step = u / (np.abs(v) ** (1 / beta))
        return step

    def optimize(self):
        best_idx = np.argmax(self.fitness)
        best_nest = self.nests[best_idx].copy()
        best_fitness = self.fitness[best_idx]

        for iteration in range(self.max_iter):
            # 1. Generate new solutions via Lévy flights
            for i in range(self.num_nests):
                step_size = 0.05 * self.area_size * self.levy_flight()
                # Move relative to the current best nest
                new_nest = (
                    self.nests[i]
                    + step_size
                    * (self.nests[i] - best_nest)
                    * np.random.randn(self.num_nodes, 2)
                )
                new_nest = np.clip(
                    new_nest, 0, self.area_size
                )  # Keep sensors inside forest boundaries

                new_fitness = self.calculate_coverage(new_nest)

                # Compare against a randomly chosen nest
                j = np.random.randint(0, self.num_nests)
                if new_fitness > self.fitness[j]:
                    self.nests[j] = new_nest
                    self.fitness[j] = new_fitness

            # 2. Abandon a fraction (pa) of worse nests and build new ones
            num_abandon = int(self.pa * self.num_nests)
            worst_indices = np.argsort(self.fitness)[:num_abandon]

            for idx in worst_indices:
                # Random walk via permuting existing solutions
                r1, r2 = np.random.randint(0, self.num_nests, size=2)
                step = np.random.rand() * (self.nests[r1] - self.nests[r2])
                new_nest = np.clip(self.nests[idx] + step, 0, self.area_size)

                self.nests[idx] = new_nest
                self.fitness[idx] = self.calculate_coverage(new_nest)

            # 3. Update global best solution
            current_best_idx = np.argmax(self.fitness)
            if self.fitness[current_best_idx] > best_fitness:
                best_fitness = self.fitness[current_best_idx]
                best_nest = self.nests[current_best_idx].copy()

            if (iteration + 1) % 30 == 0 or iteration == 0:
                print(
                    f"Iteration {iteration + 1:3d}/{self.max_iter} | Best Forest Coverage: {best_fitness * 100:.2f}%"
                )

        return best_nest, best_fitness


# --- Run Simulation ---
if __name__ == "__main__":
    np.random.seed(42)

    # Simulate deploying 25 fire sensors (12m range each) in a 100m x 100m forest zone
    optimizer = ForestFireWSNCuckooSearch(
        num_nodes=25,
        sensing_radius=12.0,
        area_size=100.0,
        num_nests=25,
        pa=0.25,
        max_iter=150,
    )

    initial_best = np.max(optimizer.fitness) * 100
    print(f"Initial Random Deployment Coverage: {initial_best:.2f}%\n")

    optimal_coords, final_coverage = optimizer.optimize()

    print(f"\nFinal Optimized Coverage: {final_coverage * 100:.2f}%")
    print("First 5 Optimized Sensor Coordinates (x, y):")
    print(np.round(optimal_coords[:5], 2))
