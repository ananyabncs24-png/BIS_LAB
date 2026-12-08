import numpy as np


class PCBRoutingGWO:

    def __init__(
        self,
        board_size,
        nets,
        obstacles,
        num_waypoints=2,
        num_wolves=30,
        max_iter=150,
    ):
        """
        board_size: tuple (width, height)
        nets: list of tuples [((start_x, start_y), (end_x, end_y)), ...]
        obstacles: list of tuples [(x_min, y_min, x_max, y_max), ...]
        num_waypoints: intermediate bend points per net
        """
        self.width, self.height = board_size
        self.nets = nets
        self.obstacles = obstacles
        self.num_waypoints = num_waypoints
        self.num_wolves = num_wolves
        self.max_iter = max_iter

        # Each net has 'num_waypoints' points, each point has 2 coordinates (x, y)
        self.dim = len(nets) * num_waypoints * 2

        # Initialize wolf positions randomly within board boundaries
        self.positions = np.random.uniform(
            low=0, high=1, size=(num_wolves, self.dim)
        )
        self.positions[:, 0::2] *= self.width
        self.positions[:, 1::2] *= self.height

    def decode_paths(self, position):
        """Converts a 1D wolf position vector into a list of coordinate paths per net."""
        paths = []
        idx = 0
        step = self.num_waypoints * 2
        for start, end in self.nets:
            coords = position[idx : idx + step].reshape((self.num_waypoints, 2))
            full_path = np.vstack([start, coords, end])
            paths.append(full_path)
            idx += step
        return paths

    def segments_intersect(self, A, B, C, D):
        """Checks if line segment AB intersects with CD."""

        def ccw(P1, P2, P3):
            return (P3[1] - P1[1]) * (P2[0] - P1[0]) > (P2[1] - P1[1]) * (
                P3[0] - P1[0]
            )

        return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

    def segment_hits_obstacle(self, A, B, obs):
        """Checks if segment AB intersects any edge of rectangular obstacle (xmin, ymin, xmax, ymax)."""
        xmin, ymin, xmax, ymax = obs
        # Check if either endpoint is inside the obstacle
        for P in (A, B):
            if xmin <= P[0] <= xmax and ymin <= P[1] <= ymax:
                return True
        # Check intersection with the 4 edges of the rectangle
        edges = [
            ((xmin, ymin), (xmax, ymin)),
            ((xmax, ymin), (xmax, ymax)),
            ((xmax, ymax), (xmin, ymax)),
            ((xmin, ymax), (xmin, ymin)),
        ]
        for E1, E2 in edges:
            if self.segments_intersect(A, B, E1, E2):
                return True
        return False

    def fitness(self, position):
        """Calculates wirelength + penalties for collisions and trace crossings."""
        paths = self.decode_paths(position)
        total_length = 0.0
        penalty = 0.0

        all_segments = []

        for net_idx, path in enumerate(paths):
            for i in range(len(path) - 1):
                p1, p2 = path[i], path[i + 1]
                # Euclidean distance (can be swapped for Manhattan: abs(dx) + abs(dy))
                total_length += np.linalg.norm(p2 - p1)
                all_segments.append((net_idx, p1, p2))

                # 1. Obstacle collision penalty
                for obs in self.obstacles:
                    if self.segment_hits_obstacle(p1, p2, obs):
                        penalty += 500.0

        # 2. Trace-to-trace crossing penalty (single-layer constraint)
        for i in range(len(all_segments)):
            for j in range(i + 1, len(all_segments)):
                net1, A, B = all_segments[i]
                net2, C, D = all_segments[j]
                if net1 != net2:  # Only penalize crossings between different nets
                    if self.segments_intersect(A, B, C, D):
                        penalty += 1000.0

        return total_length + penalty

    def optimize(self):
        alpha_pos = np.zeros(self.dim)
        alpha_score = float("inf")

        beta_pos = np.zeros(self.dim)
        beta_score = float("inf")

        delta_pos = np.zeros(self.dim)
        delta_score = float("inf")

        for iteration in range(self.max_iter):
            for i in range(self.num_wolves):
                # Enforce board boundaries
                self.positions[i, 0::2] = np.clip(
                    self.positions[i, 0::2], 0, self.width
                )
                self.positions[i, 1::2] = np.clip(
                    self.positions[i, 1::2], 0, self.height
                )

                score = self.fitness(self.positions[i])

                # Update Alpha, Beta, and Delta wolves
                if score < alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = alpha_score, alpha_pos.copy()
                    alpha_score, alpha_pos = score, self.positions[i].copy()
                elif score < beta_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = score, self.positions[i].copy()
                elif score < delta_score:
                    delta_score, delta_pos = score, self.positions[i].copy()

            # Linearly decrease parameter 'a' from 2 to 0
            a = 2 - iteration * (2 / self.max_iter)

            # Update positions of all wolves
            for i in range(self.num_wolves):
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = np.abs(C1 * alpha_pos - self.positions[i])
                X1 = alpha_pos - A1 * D_alpha

                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = np.abs(C2 * beta_pos - self.positions[i])
                X2 = beta_pos - A2 * D_beta

                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = np.abs(C3 * delta_pos - self.positions[i])
                X3 = delta_pos - A3 * D_delta

                self.positions[i] = (X1 + X2 + X3) / 3.0

        return self.decode_paths(alpha_pos), alpha_score


# --- Example Usage ---
if __name__ == "__main__":
    # 100x100 mm PCB
    board = (100, 100)

    # Define pins to connect: ((start_x, start_y), (end_x, end_y))
    pcb_nets = [
        ((10, 10), (90, 90)),
        ((10, 90), (90, 10)),
        ((50, 5), (50, 95)),
    ]

    # Define IC packages / keep-out zones: (x_min, y_min, x_max, y_max)
    ic_obstacles = [(35, 35, 65, 65)]  # Central IC blocking direct paths

    gwo_router = PCBRoutingGWO(
        board_size=board,
        nets=pcb_nets,
        obstacles=ic_obstacles,
        num_waypoints=2,
        num_wolves=40,
        max_iter=200,
    )

    best_paths, best_cost = gwo_router.optimize()

    print(f"Optimization Complete. Best Cost (Length + Penalties): {best_cost:.2f}")
    for idx, path in enumerate(best_paths):
        formatted_pts = " -> ".join([f"({p[0]:.1f}, {p[1]:.1f})" for p in path])
        print(f"Net {idx + 1}: {formatted_pts}")
