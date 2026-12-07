# V2 prototype: kept for reference; see ../kino_rrt_star.py for the current planner.
'''
Updates from V1:
    -   Uses Precomputed control inputs along with LQR
    -   Integrates Obstacles 
    -   Updates KD Tree with a batch of 50

State [x,y, delta (yaw), velocity]
Control [accleration, steering]
'''

import time
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.spatial import KDTree 
import matplotlib.pyplot as plt



class VehicleDynamicConstraints:
    def __init__(self):
        self.max_a_x = 5.3; self.max_a_y = 5.4; self.max_v = 8.34; self.min_v = 0.5
        self.max_curvature = 0.4347; self.wheelbase = 1.3; self.max_steer = 1.04
        self.max_steer_rate = 31.4; self.tire_coff = 0.58
        self.friction_circle = self.tire_coff * 9.81
        self.max_curvature_rate = self.max_steer_rate / self.wheelbase

    def check(self, state, control_prev, control, t):
        if t <= 1e-6: return False
        v = state[3]; a, delta = control
        if not (self.min_v <= v <= self.max_v): return False
        steer_rate = abs(delta - control_prev[1]) / t
        if abs(delta) > self.max_steer or steer_rate > self.max_steer_rate: return False
        k = np.tan(delta) / self.wheelbase; k_prev = np.tan(control_prev[1]) / self.wheelbase
        k_rate = abs(k - k_prev) / t; a_y = v**2 * k
        if abs(k) > self.max_curvature or k_rate > self.max_curvature_rate: return False
        if abs(a) > self.max_a_x or abs(a_y) > self.max_a_y: return False
        if np.sqrt(a**2 + a_y**2) > self.friction_circle: return False
        return True

class SteerController:
    @staticmethod
    def sample_heuristic_goal_state(x_near, bounds, constraints, T_horizon):
        x_s = np.random.uniform(bounds['x'][0], bounds['x'][1])
        y_s = np.random.uniform(bounds['y'][0], bounds['y'][1])
        theta_s = np.arctan2(y_s - x_near[1], x_s - x_near[0])
        dist = np.linalg.norm([x_s - x_near[0], y_s - x_near[1]])
        v_required = dist / T_horizon
        v_s = np.clip(v_required, constraints.min_v, constraints.max_v)
        return np.array([x_s, y_s, theta_s, v_s])
    
    @staticmethod
    def sample_full_state(bounds, v_min, v_max):
        x_s = np.random.uniform(bounds['x'][0], bounds['x'][1])
        y_s = np.random.uniform(bounds['y'][0], bounds['y'][1])
        theta_s = np.random.uniform(-np.pi, np.pi)
        v_s = np.random.uniform(v_min, v_max)
        return np.array([x_s, y_s, theta_s, v_s])

    @staticmethod
    def steer_lqr(x_near, x_rand, constraints, T, dt=0.1):
        _, _, theta_r, v_r = x_near
        L = constraints.wheelbase

        # --- FIX ---
        # The linearized model is uncontrollable at v=0.
        # Avoid solving the ARE if velocity is near zero, as it will be ill-conditioned.
        if abs(v_r) < 0.1:
            return None, None, float('inf')
        # --- END FIX ---

        A = np.array([[0,0,-v_r*np.sin(theta_r),np.cos(theta_r)],[0,0,v_r*np.cos(theta_r),np.sin(theta_r)],[0,0,0,np.tan(0)/L],[0,0,0,0]])
        B = np.array([[0,0],[0,0],[v_r/(L*np.cos(0)**2),0],[0,1]])
        Q = np.diag([1.0, 1.0, 5.0, 1.0]); R = np.diag([5.0, 1.0])
        try:
            P = solve_continuous_are(A, B, Q, R)
            K = np.linalg.inv(R) @ B.T @ P
        except (np.linalg.LinAlgError, ValueError):
            return None, None, float('inf')

        x = x_near.copy()
        trajectory = [x.copy()]
        controls = [[0, 0]]
        best_dist = np.linalg.norm(x[:2] - x_rand[:2])
        best_traj_segment = [x.copy()]
        best_controls_segment = [[0, 0]]

        for _ in range(int(T / dt)):
            error = x - x_rand
            error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi

            u_desired = -K @ error
            desired_delta, desired_a = u_desired
            prev_delta = controls[-1][1]
            max_delta_change = constraints.max_steer_rate * dt

            delta = np.clip(desired_delta, prev_delta - max_delta_change, prev_delta + max_delta_change)
            delta = np.clip(delta, -constraints.max_steer, constraints.max_steer)
            accl = np.clip(desired_a, -constraints.max_a_x, constraints.max_a_x)
            current_control = [accl, delta]
            
            # Create a temporary next state to check before applying
            x_dot_check = np.array([x[3]*np.cos(x[2]), x[3]*np.sin(x[2]), x[3]*np.tan(delta)/L, accl])
            next_x_check = x + x_dot_check * dt

            if not constraints.check(next_x_check, controls[-1], current_control, dt):
                return np.array(best_traj_segment), np.array(best_controls_segment), best_dist

            x = next_x_check
            trajectory.append(x.copy()); controls.append(current_control)
            current_dist = np.linalg.norm(x[:2] - x_rand[:2])
            if current_dist < best_dist:
                best_dist, best_traj_segment, best_controls_segment = current_dist, list(trajectory), list(controls)
                
        return np.array(best_traj_segment), np.array(best_controls_segment), best_dist


class Node:
    def __init__(self, state, parent=None, cost=0.0, trajectory=None, controls=None):
        self.state, self.parent, self.cost = state, parent, cost
        self.trajectory_to_parent, self.controls_to_parent = trajectory, controls

class MotionPrimitiveGenerator:
    def __init__(self, constraints, dt=0.1, horizon=1.5):
        self.constraints = constraints
        self.dt = dt
        self.horizon = horizon
        self.primitives = self._generate()

    def _generate(self):
        primitives = []
        control_inputs = [
            (-2.8, 0.0), (-1.5, 0.0), (0.0, 0.0), (1, 0.0), (1.5, 0.0), (2.5, 0.0), (3.5, 0.0), (5.0, 0.0),
            (0.0, -1.04), (0.0, -0.78), (0.0, -0.34), (0.0, -0.14), (0.0, 0.14), (0.0, 0.34), (0.0, 0.78), (0.0, 1.04),
            (1.0, 0.14), (-1.0, -0.14), (2.0, 0.14), (-2.0, -0.14), (1.0, 0.34), (-1.0, -0.34),
            (2.0, 0.34), (-2.0, -0.34), (1.0, 0.78), (-1.0, -0.78), (1.0, 1.04), (-1.0, -1.04)
        ]
        start_state = np.array([0.0, 0.0, 0.0, 1.0])

        for a, delta in control_inputs:
            state = start_state.copy()
            trajectory = [state.copy()]
            controls = [[0, 0]]
            num_steps = int(self.horizon / self.dt)
            for _ in range(num_steps):
                v = state[3]
                L = self.constraints.wheelbase
                x_dot = np.array([v * np.cos(state[2]), v * np.sin(state[2]), v * np.tan(delta) / L, a])
                next_state = state + x_dot * self.dt
                if not self.constraints.check(next_state, controls[-1], [a, delta], self.dt):
                    break
                state = next_state
                trajectory.append(state.copy())
                controls.append([a, delta])
            if len(trajectory) > 1:
                primitives.append({'trajectory': np.array(trajectory), 'controls': np.array(controls)})
        return primitives

    @staticmethod
    def transform_primitive(primitive, start_node_state):
        traj = primitive['trajectory'].copy()
        controls = primitive['controls'].copy()
        x_start, y_start, theta_start, v_start = start_node_state
        p_theta_start = traj[0, 2]
        d_theta = theta_start - p_theta_start
        c, s = np.cos(d_theta), np.sin(d_theta)
        rot_matrix = np.array([[c, -s], [s, c]])
        
        traj[:, :2] -= traj[0, :2]
        traj[:, :2] = traj[:, :2] @ rot_matrix.T
        traj[:, :2] += start_node_state[:2]
        traj[:, 2] = (traj[:, 2] + d_theta + np.pi) % (2 * np.pi) - np.pi
        traj[:, 3] += (v_start - traj[0, 3])
        return traj, controls

class KinoRRTStar:
    def __init__(self, x_start, x_goal, bounds, constraints, obstacles, max_iter=2000, goal_tol=1.5):
        self.start_node = Node(x_start, cost=0.0)
        self.goal_state = x_goal
        self.nodes = [self.start_node]
        self.weights = np.array([1.0, 1.0, 0.5, 0.2])
        self.kdtree = KDTree([self.start_node.state * self.weights])
        self.bounds, self.constraints, self.obstacles = bounds, constraints, obstacles
        self.max_iter, self.goal_tol = max_iter, goal_tol
        self.steer_time_max, self.dt = 2.0, 0.3
        self.rewire_gamma = 250.0
        self.primitive_generator = MotionPrimitiveGenerator(self.constraints, self.dt, horizon=1.0)
        self.motion_primitives = self.primitive_generator.primitives
        self.lqr_fallback_threshold = 3.0

    def is_collision_free(self, trajectory):
        """Checks if the entire trajectory is free from collisions."""
        if trajectory is None: return False
        for state in trajectory:
            x, y = state[0], state[1]
            for ox, oy, r in self.obstacles:
                if (x - ox)**2 + (y - oy)**2 <= r**2:
                    return False 
        return True 

    def plan(self):

        count_preplaned, count_lqr = 0, 0
        start_time = time.time()
        for i in range(self.max_iter):
            print(f"Iteration: {i}", end='\r')
            
            # Sample a random point
            if np.random.rand() < 0.3:
                x_rand = self.goal_state
            else:
                x_rand = SteerController.sample_full_state(self.bounds, self.constraints.min_v, self.constraints.max_v)

            # Skip if the sampled point is inside an obstacle
            if not self.is_collision_free([x_rand]):
                continue

            _, nearest_idx = self.kdtree.query(x_rand * self.weights, k=1)
            nearest_node = self.nodes[nearest_idx]

            # --- HYBRID EXTENSION ---
            best_primitive_traj, best_primitive_controls, best_primitive_dist = None, None, float('inf')
            for primitive in self.motion_primitives:
                traj_p, controls_p = self.primitive_generator.transform_primitive(primitive, nearest_node.state)
                if not self.is_collision_free(traj_p):
                    continue
                dist_p = self.distance(traj_p[-1], x_rand)
                if dist_p < best_primitive_dist:
                    best_primitive_dist, best_primitive_traj, best_primitive_controls = dist_p, traj_p, controls_p

            traj, controls = None, None
            if best_primitive_dist < self.lqr_fallback_threshold:
                traj, controls = best_primitive_traj, best_primitive_controls
                count_preplaned += 1
            else:
                adaptive_steer_time = min(self.steer_time_max, (self.distance(nearest_node.state, x_rand) / self.constraints.max_v) * 1.5)
                lqr_traj, lqr_controls, _ = SteerController.steer_lqr(nearest_node.state, x_rand, self.constraints, adaptive_steer_time, self.dt)
                if lqr_traj is not None and len(lqr_traj) > 1 and self.is_collision_free(lqr_traj):
                    traj, controls = lqr_traj, lqr_controls
                    count_lqr += 1

            if traj is None: continue
            
            x_new = traj[-1]
            if i % 50 == 0: self.kdtree = KDTree([n.state * self.weights for n in self.nodes])

            # --- RRT* ---
            rewire_radius = self.get_rewire_radius()
            near_indices = self.kdtree.query_ball_point(x_new * self.weights, r=rewire_radius)
            near_nodes = [self.nodes[j] for j in near_indices if j < len(self.nodes)]
            if not near_nodes: near_nodes.append(nearest_node)

            best_parent, best_traj, best_controls = nearest_node, traj, controls
            min_cost = best_parent.cost + self.trajectory_cost(best_traj, best_controls)
            
            for near_node in near_nodes:
                traj_to_new, ctrls_to_new, _ = SteerController.steer_lqr(near_node.state, x_new, self.constraints, self.steer_time_max, self.dt)
                if traj_to_new is not None and len(traj_to_new) > 1 and np.linalg.norm(traj_to_new[-1][:2] - x_new[:2]) < 0.5 and self.is_collision_free(traj_to_new):
                    cost = near_node.cost + self.trajectory_cost(traj_to_new, ctrls_to_new)
                    if cost < min_cost:
                        min_cost, best_parent, best_traj, best_controls = cost, near_node, traj_to_new, ctrls_to_new
            
            new_node = Node(x_new, best_parent, min_cost, best_traj, best_controls)
            self.nodes.append(new_node)
            
            for near_node in near_nodes:
                if near_node is not best_parent:
                    traj_from_new, ctrls_from_new, _ = SteerController.steer_lqr(new_node.state, near_node.state, self.constraints, self.steer_time_max, self.dt)
                    if traj_from_new is not None and len(traj_from_new) > 1 and np.linalg.norm(traj_from_new[-1][:2] - near_node.state[:2]) < 0.5 and self.is_collision_free(traj_from_new):
                        cost_via_new = new_node.cost + self.trajectory_cost(traj_from_new, ctrls_from_new)
                        if cost_via_new < near_node.cost:
                            near_node.parent, near_node.cost = new_node, cost_via_new
                            near_node.trajectory_to_parent, near_node.controls_to_parent = traj_from_new, ctrls_from_new

            if self.distance(new_node.state, self.goal_state, pos_only=True) < self.goal_tol:
                print(f"\nGoal reached at iteration {i}!")
                print(f'Pre planned segments : {round(count_preplaned / (count_preplaned+count_lqr)*100, 2)}%')
                print(f'Time : {round(time.time()-start_time, 4)}s')
                return self.get_path(new_node)
        
        print(f"\nFailed to find path in {self.max_iter} iterations.")
        return None

    def distance(self, s1, s2, pos_only=False):
        if pos_only: return np.linalg.norm(s1[:2] - s2[:2])
        error = s1 - s2
        error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
        return np.linalg.norm(error * self.weights)

    def trajectory_cost(self, traj, controls):
        if traj is None or len(traj) <= 1: return float('inf')
        control_effort = np.sum(np.linalg.norm(controls, axis=1)**2)
        time_cost = len(traj) * self.dt
        return time_cost + 0.05 * control_effort

    def get_rewire_radius(self):
        return min(self.rewire_gamma * (np.log(len(self.nodes) + 1) / (len(self.nodes) + 1))**(1/4), 10)

    def get_path(self, end_node):
        path = []; node = end_node
        while node.parent is not None:
            path.insert(0, node.trajectory_to_parent)
            node = node.parent
        return np.concatenate(path, axis=0) if path else np.array([])

if __name__ == '__main__':
    start = np.array([0, 0, np.deg2rad(45), 1.0])
    goal = np.array([10, 10, np.deg2rad(45), 1.0])
    bounds = {'x': [-2, 12], 'y': [-2, 12]}
    
    # circular obstacles: (center_x, center_y, radius)
    obstacles = [
        (6, 6, 1.2)
    ]

    rrt_star = KinoRRTStar(start, goal, bounds, VehicleDynamicConstraints(), obstacles, max_iter=3000, goal_tol=1.0)
    path = rrt_star.plan()

    if path is not None and len(path) > 0:
        plt.figure(figsize=(12, 12))
        
        # Plot expanded tree
        for node in rrt_star.nodes:
            if node.parent:
                plt.plot(node.trajectory_to_parent[:,0], node.trajectory_to_parent[:,1], color='cyan', linewidth=0.5)
        
        # Plot final path
        plt.plot(path[:, 0], path[:, 1], color='b', linewidth=2, label='Final Path')
        plt.plot(start[0], start[1], 'go', markersize=10, label='Start')
        plt.plot(goal[0], goal[1], 'ro', markersize=10, label='Goal')
        
        # Plot obstacles
        for (ox, oy, r) in obstacles:
            circle = plt.Circle((ox, oy), r, color='r', fill=False, linewidth=2)
            plt.gca().add_patch(circle)
            
        plt.title('Kinodynamic RRT* with Obstacles')
        plt.xlabel('X (m)'); plt.ylabel('Y (m)')
        plt.grid(True); plt.axis('equal'); plt.legend()
        plt.show()
