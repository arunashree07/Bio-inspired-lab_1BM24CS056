import math
import numpy as np


class ImprovedCuckooPathPlanner:

    def __init__(
        self,
        start,
        goal,
        obstacles,
        bounds=(0, 100),
        n_waypoints=5,
        n_nests=30,
        max_iter=200,
    ):
        self.start = np.array(start, dtype=float)
        self.goal = np.array(goal, dtype=float)
        self.obstacles = obstacles
        self.low, self.high = bounds
        self.n_waypoints = n_waypoints
        self.dim = n_waypoints * 2
        self.n_nests = n_nests
        self.max_iter = max_iter

        self.alpha_max, self.alpha_min = 0.8, 0.05
        self.pa_max, self.pa_min = 0.45, 0.10
        self.beta = 1.5 

    def _tent_chaotic_init(self):
        """Generate initial nests using a Tent chaotic map for better coverage."""
        pop = np.zeros((self.n_nests, self.dim))
        x = np.random.uniform(0.1, 0.9, self.dim)
        for i in range(self.n_nests):
            x = np.where(x < 0.5, 2 * x, 2 * (1 - x))
            x = np.clip(x + np.random.uniform(-1e-4, 1e-4, self.dim), 0.01, 0.99)
            pop[i] = self.low + x * (self.high - self.low)
        return pop

    def _levy_flight(self):
        """Generate Lévy flight step vector via Mantegna's algorithm."""
        num = math.gamma(1 + self.beta) * math.sin(math.pi * self.beta / 2)
        den = (
            math.gamma((1 + self.beta) / 2)
            * self.beta
            * (2 ** ((self.beta - 1) / 2))
        )
        sigma = (num / den) ** (1 / self.beta)

        u = np.random.normal(0, sigma, size=self.dim)
        v = np.random.normal(0, 1, size=self.dim)
        return u / (np.abs(v) ** (1 / self.beta))

    def _decode_path(self, nest):
        """Convert 1D nest vector into full 2D waypoint path."""
        waypoints = nest.reshape((self.n_waypoints, 2))
        return np.vstack([self.start, waypoints, self.goal])

    def _segment_circle_collision(self, p1, p2, center, radius):
        """Check minimum distance from line segment p1-p2 to circle center."""
        d = p2 - p1
        f = p1 - center
        len_sq = np.dot(d, d)
        if len_sq == 0:
            dist = np.linalg.norm(f)
        else:
            t = np.clip(-np.dot(f, d) / len_sq, 0.0, 1.0)
            closest = p1 + t * d
            dist = np.linalg.norm(closest - center)
        return max(0.0, radius - dist)

    def fitness(self, nest):
        """Evaluate path cost: length + collision penalty + smoothness penalty."""
        path = self._decode_path(nest)

        diffs = np.diff(path, axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        total_length = np.sum(seg_lengths)

        collision_penalty = 0.0
        safety_margin = 1.5
        for i in range(len(path) - 1):
            for ox, oy, r in self.obstacles:
                penetration = self._segment_circle_collision(
                    path[i], path[i + 1], np.array([ox, oy]), r + safety_margin
                )
                if penetration > 0:
                    collision_penalty += 1000.0 + 500.0 * penetration

        smoothness_penalty = 0.0
        for i in range(1, len(diffs)):
            norm1, norm2 = seg_lengths[i - 1], seg_lengths[i]
            if norm1 > 1e-6 and norm2 > 1e-6:
                cos_angle = np.clip(
                    np.dot(diffs[i - 1], diffs[i]) / (norm1 * norm2), -1.0, 1.0
                )
                angle = np.arccos(cos_angle)
                smoothness_penalty += angle

        return total_length + collision_penalty + 2.0 * smoothness_penalty

    def optimize(self):
        nests = self._tent_chaotic_init()
        costs = np.array([self.fitness(n) for n in nests])

        best_idx = np.argmin(costs)
        best_nest = nests[best_idx].copy()
        best_cost = costs[best_idx]

        for t in range(self.max_iter):
            progress = t / self.max_iter
            alpha = self.alpha_max * ((self.alpha_min / self.alpha_max) ** progress)
            pa = self.pa_max - (self.pa_max - self.pa_min) * progress

            for i in range(self.n_nests):
                step = alpha * self._levy_flight() * (nests[i] - best_nest)
                candidate = np.clip(nests[i] + step, self.low, self.high)
                cand_cost = self.fitness(candidate)

                j = np.random.randint(0, self.n_nests)
                if cand_cost < costs[j]:
                    nests[j] = candidate
                    costs[j] = cand_cost

            abandon_mask = np.random.rand(self.n_nests) < pa
            perm1 = np.random.permutation(self.n_nests)
            perm2 = np.random.permutation(self.n_nests)

            for i in range(self.n_nests):
                if abandon_mask[i]:
                    step_size = np.random.rand() * (
                        nests[perm1[i]] - nests[perm2[i]]
                    )
                    candidate = np.clip(nests[i] + step_size, self.low, self.high)
                    cand_cost = self.fitness(candidate)
                    if cand_cost < costs[i]:
                        nests[i] = candidate
                        costs[i] = cand_cost

            curr_best_idx = np.argmin(costs)
            if costs[curr_best_idx] < best_cost:
                best_cost = costs[curr_best_idx]
                best_nest = nests[curr_best_idx].copy()

        return self._decode_path(best_nest), best_cost



if __name__ == "__main__":
    np.random.seed(42)

    start_pos = (5, 5)
    goal_pos = (95, 95)
    obstacle_map = [
        (25, 25, 10),
        (50, 45, 12),
        (70, 75, 10),
        (35, 70, 8),
        (75, 30, 9),
    ]

    planner = ImprovedCuckooPathPlanner(
        start=start_pos,
        goal=goal_pos,
        obstacles=obstacle_map,
        bounds=(0, 100),
        n_waypoints=6,
        n_nests=40,
        max_iter=250,
    )

    optimal_path, final_cost = planner.optimize()
    print(f"Final Path Cost: {final_cost:.2f}")
    print("Optimal Waypoints (Start -> Goal):")
    for pt in optimal_path:
        print(f"  ({pt[0]:.2f}, {pt[1]:.2f})")
