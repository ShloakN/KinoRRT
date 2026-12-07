# Original prototype (V1): kinodynamic RRT* with LQR steering only, no obstacles.
# Kept for reference; see ../kino_rrt_star.py for the current planner.

import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.spatial import KDTree 
import matplotlib.pyplot as plt

class VehicleDynamicConstraints:
    def __init__(self):
        self.max_a_x = 5.3; self.max_a_y = 5.4; self.max_v = 8.34; self.min_v = 0.5
        self.max_curvature = 0.4347; self.wheelbase = 1.3; self.max_steer = 0.44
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
        _, _, theta_r, v_r = x_near; L = constraints.wheelbase
        A = np.array([[0,0,-v_r*np.sin(theta_r),np.cos(theta_r)],[0,0,v_r*np.cos(theta_r),np.sin(theta_r)],[0,0,0,np.tan(0)/L],[0,0,0,0]])
        B = np.array([[0,0],[0,0],[v_r/(L*np.cos(0)**2),0],[0,1]])
        Q = np.diag([1.0, 1.0, 5.0, 1.0]); R = np.diag([5.0, 1.0])
        try:
            P = solve_continuous_are(A, B, Q, R)
            K = np.linalg.inv(R) @ B.T @ P
        except np.linalg.LinAlgError: return None, None, float('inf')

        x = x_near.copy()
        trajectory = [x.copy()]; controls = [[0, 0]]
        best_dist = np.linalg.norm(x[:2] - x_rand[:2])
        best_traj_segment = [x.copy()]; best_controls_segment = [[0, 0]]

        for _ in range(int(T / dt)):
            error = x - x_rand
            error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
            u_desired = -K @ error; desired_delta, desired_a = u_desired
            prev_delta = controls[-1][1]; max_delta_change = constraints.max_steer_rate * dt
            delta = np.clip(desired_delta, prev_delta - max_delta_change, prev_delta + max_delta_change)
            delta = np.clip(delta, -constraints.max_steer, constraints.max_steer)
            a = np.clip(desired_a, -constraints.max_a_x, constraints.max_a_x)
            current_control = [a, delta]
            if not constraints.check(x, controls[-1], current_control, dt):
                return np.array(best_traj_segment), np.array(best_controls_segment), best_dist

            x_dot = np.array([x[3]*np.cos(x[2]), x[3]*np.sin(x[2]), x[3]*np.tan(delta)/L, a])
            x += x_dot * dt
            trajectory.append(x.copy()); controls.append(current_control)
            current_dist = np.linalg.norm(x[:2] - x_rand[:2])
            if current_dist < best_dist:
                best_dist, best_traj_segment, best_controls_segment = current_dist, list(trajectory), list(controls)
                
        return np.array(best_traj_segment), np.array(best_controls_segment), best_dist

class Node:
    def __init__(self, state, parent=None, cost=0.0, trajectory=None, controls=None):
        self.state, self.parent, self.cost = state, parent, cost
        self.trajectory_to_parent, self.controls_to_parent = trajectory, controls

class KinoRRTStar:
    def __init__(self, x_start, x_goal, bounds, constraints, max_iter=2000, goal_tol=1.5):
        self.start_node = Node(x_start, cost=0.0)
        self.goal_state = x_goal
    
        self.nodes = [self.start_node]
        # OPTIMIZATION: self.kdtree stores weighted states for fast searching
        self.weights = np.array([1.0, 1.0, 0.5, 0.2]) # Weights for distance metric
        self.kdtree = KDTree([self.start_node.state * self.weights])

        self.bounds, self.constraints = bounds, constraints
        self.max_iter, self.goal_tol = max_iter, goal_tol
        self.steer_time_max, self.dt = 2.0, 0.1
        self.rewire_gamma = 50.0

    def plan(self):
        itr = 0
        for i in range(self.max_iter):
            print(itr, end='\r')
            itr += 1
            # Hybrid Sampling
            if np.random.rand() < 0.1:
                x_rand = self.goal_state
                
                _, nearest_idx = self.kdtree.query(x_rand * self.weights, k=1)
                nearest_node = self.nodes[nearest_idx]
            else:
                # Use a mix of heuristic and random sampling
                if np.random.rand() < 0.5:
                    x_rand = SteerController.sample_heuristic_goal_state(self.nodes[-1].state, self.bounds, self.constraints, self.steer_time_max)
                else:
                    x_rand = SteerController.sample_full_state(self.bounds, self.constraints.min_v, self.constraints.max_v)
                _, nearest_idx = self.kdtree.query(x_rand * self.weights, k=1)
                nearest_node = self.nodes[nearest_idx]

            dist_to_rand = self.distance(nearest_node.state, x_rand)
            adaptive_steer_time = min(self.steer_time_max, (dist_to_rand / self.constraints.max_v) * 1.5)
            traj, controls, _ = SteerController.steer_lqr(nearest_node.state, x_rand, self.constraints, adaptive_steer_time, self.dt)
            if traj is None or len(traj) <= 1: continue

            x_new = traj[-1]

            rewire_radius = self.get_rewire_radius()
            # Scale radius for weighted space
            near_indices = self.kdtree.query_ball_point(x_new * self.weights, r=rewire_radius)
            near_nodes = [self.nodes[j] for j in near_indices]
            if not near_nodes: near_nodes.append(nearest_node)

            # Choose Parent
            best_parent, best_traj, best_controls = nearest_node, traj, controls
            min_cost = best_parent.cost + self.trajectory_cost(best_traj, best_controls)
            for near_node in near_nodes:
                traj_to_new, controls_to_new, _ = SteerController.steer_lqr(near_node.state, x_new, self.constraints, self.steer_time_max, self.dt)
                if traj_to_new is not None and len(traj_to_new) > 1:
                    cost = near_node.cost + self.trajectory_cost(traj_to_new, controls_to_new)
                    if cost < min_cost:
                        min_cost, best_parent, best_traj, best_controls = cost, near_node, traj_to_new, controls_to_new
            
            new_node = Node(x_new, best_parent, min_cost, best_traj, best_controls)
            self.nodes.append(new_node)
            # OPTIMIZATION: Rebuild the KD-Tree with the new node's state
            self.kdtree = KDTree([n.state * self.weights for n in self.nodes])
            
            # Rewire
            for near_node_idx in near_indices:
                near_node = self.nodes[near_node_idx]
                if near_node is not best_parent:
                    traj_from_new, controls_from_new, _ = SteerController.steer_lqr(new_node.state, near_node.state, self.constraints, self.steer_time_max, self.dt)
                    if traj_from_new is not None and len(traj_from_new) > 1:
                        cost_via_new = new_node.cost + self.trajectory_cost(traj_from_new, controls_from_new)
                        if cost_via_new < near_node.cost:
                            near_node.parent, near_node.cost = new_node, cost_via_new
                            near_node.trajectory_to_parent, near_node.controls_to_parent = traj_from_new, controls_from_new
            
            if self.distance(new_node.state, self.goal_state, pos_only=True) < self.goal_tol:
                print(f"Goal reached at iteration {i}!")
                return self.get_path(new_node) # Path to goal is already implicitly handled by RRT*
        
        print(f"Failed to find path in {self.max_iter} iterations.")
        return None

    def distance(self, s1, s2, pos_only=False):
        if pos_only: return np.linalg.norm(s1[:2] - s2[:2])
        error = s1 - s2
        error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
        return np.linalg.norm(error * self.weights)

    def trajectory_cost(self, traj, controls):
        if traj is None or len(traj) <= 1: return float('inf')
        control_effort = np.sum(np.linalg.norm(controls, axis=1)**2)
        return len(traj) * self.dt + 0.05 * control_effort

    def get_rewire_radius(self):
        return min(self.rewire_gamma * (np.log(len(self.nodes) + 1) / (len(self.nodes) + 1))**(1/4), 5.0)

    def get_path(self, end_node):
        path = []; node = end_node
        while node.parent is not None:
            path.insert(0, node.trajectory_to_parent); node = node.parent
        return np.concatenate(path, axis=0) if path else np.array([])

if __name__ == '__main__':
    start = np.array([0, 0, 0, 1.0]); goal = np.array([8, 8, np.pi/2, 1.0])
    bounds = {'x': [-2, 12], 'y': [-2, 12]}
    rrt_star = KinoRRTStar(start, goal, bounds, VehicleDynamicConstraints(), max_iter=2000, goal_tol=1.0)
    path = rrt_star.plan()

    if path is not None and len(path) > 0:
        plt.figure(figsize=(10, 10))
        for node in rrt_star.nodes:
            if node.parent: plt.plot(node.trajectory_to_parent[:,0], node.trajectory_to_parent[:,1], color='cyan', linewidth=0.5)
        plt.plot(path[:,0], path[:,1], color='blue', linewidth=2, label='Final Path')
        plt.plot(start[0], start[1], 'go', markersize=10, label='Start')
        plt.plot(goal[0], goal[1], 'ro', markersize=10, label='Goal')
        plt.title('Kinodynamic RRT*'); plt.xlabel('X (m)'); plt.ylabel('Y (m)')
        plt.grid(True); plt.axis('equal'); plt.legend(); plt.show()
