'''
Kinodynamic RRT* (V3) for car-like vehicles.

Updates from V2:
    -   Uses offline computed Motion Planning Library.
    -   Integrated Drivable Area ie. cost map
    -   Uses Cacheing for Riccati equation 
    -   Cost Based goal sampling
    -   Updates KD Tree with a batch of 50
    -   Used JIT compiler

State [x,y, delta (yaw), velocity]
Control [accleration, steering]
'''

import functools
import time
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.spatial import KDTree 
import matplotlib.pyplot as plt
import pickle
import os
from numba import jit
import argparse
import maps

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LIBRARY = os.path.join(HERE, 'motion_libraries', 'motion_library.pkl')


class VehicleDynamicConstraints:
    def __init__(self):
        self.max_a_x = 5.3
        self.max_a_y = 5.4
        self.max_v = 8.34
        self.min_v = 0.5
        self.max_curvature = 0.4347
        self.wheelbase = 1.3
        self.max_steer = 1.04
        self.max_steer_rate = 31.4
        self.tire_coff = 0.58
        self.friction_circle = self.tire_coff * 9.81
        self.max_curvature_rate = self.max_steer_rate / self.wheelbase

    def check(self, state, control_prev, control, t):

        if t <= 1e-6: return False

        v = state[3]; a, delta = control
        if not (self.min_v <= v <= self.max_v): return False

        steer_rate = abs(delta - control_prev[1]) / t
        if abs(delta) > self.max_steer or steer_rate > self.max_steer_rate: return False

        k = np.tan(delta) / self.wheelbase
        k_prev = np.tan(control_prev[1]) / self.wheelbase
        k_rate = abs(k - k_prev) / t; a_y = v**2 * k
        if abs(k) > self.max_curvature or k_rate > self.max_curvature_rate: return False

        if abs(a) > self.max_a_x or abs(a_y) > self.max_a_y: return False
        if np.sqrt(a**2 + a_y**2) > self.friction_circle: return False

        return True
    
@functools.lru_cache(maxsize=2000)
def get_body_frame_lqr_gain(v_rounded, wheelbase):
    """
    Computes LQR gain for a vehicle aligned with the x-axis (theta=0).
    Cached based on rounded velocity to avoid re-solving ARE.
    """
    v = v_rounded
    L = wheelbase
    
    # System Matrices linearized around theta=0
    # A = [[0, 0, -v*sin(0), cos(0)],  => [[0, 0, 0, 1],
    #      [0, 0,  v*cos(0), sin(0)],  =>  [0, 0, v, 0], ...
    A = np.array([
        [0, 0, 0, 1],
        [0, 0, v, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ])
    
    # B = [[0, 0], [0, 0], [v / L*cos(0)^2, 0], [0, 1]]
    B = np.array([
        [0, 0],
        [0, 0],
        [v/L, 0],
        [0, 1]
    ])
    
    Q = np.diag([1.0, 1.0, 5.0, 1.0])
    R = np.diag([5, 0.1])#np.diag([3.0, 0.2])
    
    try:
        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.inv(R) @ B.T @ P
        return K
    except (np.linalg.LinAlgError, ValueError):
        return None

@jit(nopython=True, cache=True)
def integrate_lqr_dynamics(x_start, x_goal, K, T, dt, 
                          wheelbase, max_steer, max_v, min_v, 
                          max_a_x, max_a_y, max_steer_rate, 
                          max_curvature, max_curvature_rate, friction_circle):
    n_steps = int(T / dt)
    
    # Pre-allocate OUTPUT arrays only
    trajectory = np.zeros((n_steps + 1, 4))
    controls = np.zeros((n_steps + 1, 2))
    
    # Initialize state from input
    trajectory[0] = x_start
    
    # Maintain state as scalars to avoid array allocation inside loop
    cx, cy, ctheta, cv = x_start[0], x_start[1], x_start[2], x_start[3]
    
    prev_delta = 0.0 
    best_dist = np.inf
    valid_length = 0
    
    two_pi = 2 * np.pi
    max_delta_change = max_steer_rate * dt
    
    for i in range(n_steps):
        # 1. Calculate Error (Scalar math)
        ex = cx - x_goal[0]
        ey = cy - x_goal[1]
        etheta = (ctheta - x_goal[2] + np.pi) % two_pi - np.pi
        ev = cv - x_goal[3] # Assuming goal has velocity, otherwise 0
        
        # 2. LQR Control Law (Unrolled dot product)
        # K is (2, 4), error is (4,)
        u_steer = -(K[0,0]*ex + K[0,1]*ey + K[0,2]*etheta + K[0,3]*ev)
        u_acc   = -(K[1,0]*ex + K[1,1]*ey + K[1,2]*etheta + K[1,3]*ev)
        
        # 3. Apply Constraints
        # Steer Rate
        lower_d = prev_delta - max_delta_change
        upper_d = prev_delta + max_delta_change
        delta = min(max(u_steer, lower_d), upper_d)
        
        # Absolute Steer
        delta = min(max(delta, -max_steer), max_steer)
        
        # Acceleration
        accl = min(max(u_acc, -max_a_x), max_a_x)
        
        # 4. Kinematic Update
        nx = cx + (cv * np.cos(ctheta)) * dt
        ny = cy + (cv * np.sin(ctheta)) * dt
        ntheta = ctheta + (cv * np.tan(delta) / wheelbase) * dt
        nv = cv + accl * dt
        
        # 5. Validate Constraints
        if nv < min_v or nv > max_v:
            return trajectory[:i+1], controls[:i+1], best_dist, False
            
        # Friction Circle
        k_curr = np.tan(delta) / wheelbase
        a_y = nv**2 * k_curr
        if np.sqrt(accl**2 + a_y**2) > friction_circle:
             return trajectory[:i+1], controls[:i+1], best_dist, False
        
        # Update State scalars
        cx, cy, ctheta, cv = nx, ny, ntheta, nv
        prev_delta = delta
        
        # Write to Output Arrays
        trajectory[i+1, 0] = cx
        trajectory[i+1, 1] = cy
        trajectory[i+1, 2] = ctheta
        trajectory[i+1, 3] = cv
        
        controls[i+1, 0] = accl
        controls[i+1, 1] = delta
        
        # Distance Check
        dist = np.sqrt((cx - x_goal[0])**2 + (cy - x_goal[1])**2)
        if dist < best_dist:
            best_dist = dist
            valid_length = i + 2

    return trajectory[:valid_length], controls[:valid_length], best_dist, True


@jit(nopython=True, cache=True)
def check_collision_jit(trajectory, obstacles, x_min, x_max, y_min, y_max):

    n_points = len(trajectory)
    n_obs = len(obstacles)
    
    for i in range(n_points):
        x = trajectory[i, 0]
        y = trajectory[i, 1]
        
        # Bounds check
        if x < x_min or x > x_max or y < y_min or y > y_max:
            return False
            
        # Point-Circle check
        for j in range(n_obs):
            ox = obstacles[j, 0]
            oy = obstacles[j, 1]
            r = obstacles[j, 2]
            if (x - ox)**2 + (y - oy)**2 <= r**2:
                return False
        
        # Line Segment-Circle Intersection 
        if i < n_points - 1:
            x2 = trajectory[i+1, 0]
            y2 = trajectory[i+1, 1]
            
            dx = x2 - x
            dy = y2 - y
            
            # Optimization: Skip complex math if segment is far from obstacle
            for j in range(n_obs):
                ox = obstacles[j, 0]
                oy = obstacles[j, 1]
                r = obstacles[j, 2]
                
                fx = x - ox
                fy = y - oy
                
                a = dx*dx + dy*dy
                b = 2*(fx*dx + fy*dy)
                c = fx*fx + fy*fy - r*r
                
                disc = b*b - 4*a*c
                if disc >= 0:
                    disc_sqrt = np.sqrt(disc)
                    t1 = (-b - disc_sqrt) / (2*a + 1e-6)
                    t2 = (-b + disc_sqrt) / (2*a + 1e-6)
                    
                    if (0.0 <= t1 <= 1.0) or (0.0 <= t2 <= 1.0):
                        return False       
    return True

@jit(nopython=True, cache=True)
def transform_primitive_jit(traj_points, val_ctrl, x_start, y_start, theta_start, v_start):

    n = len(traj_points)
    new_traj = np.empty_like(traj_points)
    controls = np.empty((n, 2))
    
    controls[:, 0] = val_ctrl[0]
    controls[:, 1] = val_ctrl[1]

    p_theta_start = traj_points[0, 2]
    d_theta = theta_start - p_theta_start
    
    c = np.cos(d_theta)
    s = np.sin(d_theta)
    
    v_diff = v_start - traj_points[0, 3]
    
    x0_p = traj_points[0, 0]
    y0_p = traj_points[0, 1]
    
    two_pi = 2 * np.pi
    
    for i in range(n):
        # Translation to origin
        px = traj_points[i, 0] - x0_p
        py = traj_points[i, 1] - y0_p
        
        # Rotation + Translation back
        new_traj[i, 0] = (px * c - py * s) + x_start
        new_traj[i, 1] = (px * s + py * c) + y_start
        
        # Angle normalization
        angle = traj_points[i, 2] + d_theta
        new_traj[i, 2] = (angle + np.pi) % two_pi - np.pi
        
        # Velocity shift
        new_traj[i, 3] = traj_points[i, 3] + v_diff
        
    return new_traj, controls

@jit(nopython=True, cache=True)
def get_cost_jit(trajectory, cost_map, resolution, size_x, size_y):
    cost = 0.0
    for i in range(len(trajectory)):
        ix = int(trajectory[i, 0] / resolution)
        iy = int(trajectory[i, 1] / resolution)
        
        if 0 <= ix < size_x and 0 <= iy < size_y:
            cost += cost_map[iy, ix]
    return cost

class SteerController:

    @staticmethod
    def sample_full_state(bounds, v_min, v_max):
        x_s = np.random.uniform(bounds['x'][0], bounds['x'][1])
        y_s = np.random.uniform(bounds['y'][0], bounds['y'][1])

        theta_s = np.random.uniform(-np.pi, np.pi)
        v_s = np.random.uniform(v_min, v_max)

        return np.array([x_s, y_s, theta_s, v_s])

    #@profile
    @staticmethod
    def steer_lqr(x_near, x_rand, constraints, T, dt=0.1):
        _, _, theta_r, v_r = x_near
        L = constraints.wheelbase
        
        if abs(v_r) < 0.1: return None, None, float('inf')

        # --- OPTIMIZATION START ---
        # Discretize velocity for cache hit (0.1 m/s resolution)
        v_key = round(v_r, 1)
        
        # Retrieve Body-Frame Gain (Theta=0)
        K_body = get_body_frame_lqr_gain(v_key, L)
        
        if K_body is None:
            return None, None, float('inf')

        # Rotate Gain to Global Frame
        c, s = np.cos(theta_r), np.sin(theta_r)
        
        # Rotation matrix that transforms Global Error -> Body Error
        Rot = np.array([
            [ c, s, 0, 0],
            [-s, c, 0, 0],
            [ 0, 0, 1, 0],
            [ 0, 0, 0, 1]
        ])
        
        K = K_body @ Rot
        # --- OPTIMIZATION END ---

        trajectory, controls, best_dist, valid = integrate_lqr_dynamics(
            x_near, x_rand, K, T, dt,
            constraints.wheelbase, constraints.max_steer, constraints.max_v, constraints.min_v,
            constraints.max_a_x, constraints.max_a_y, constraints.max_steer_rate,
            constraints.max_curvature, constraints.max_curvature_rate, constraints.friction_circle
        )
        
        if not valid:
             # Logic to handle invalid trajectory, or return partial best
             return trajectory, controls, best_dist
             
        return trajectory, controls, best_dist

        '''x = x_near.copy()
        trajectory = [x.copy()]
        controls = [[0, 0]] # [acc, steer]
        best_dist = np.linalg.norm(x[:2] - x_rand[:2])
        best_traj_segment = [x.copy()]
        best_controls_segment = [[0, 0]]

        for _ in range(int(T / dt)):
            error = x - x_rand
            error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
            
            # Apply pre-rotated K to global error
            u_desired = -K @ error

            desired_delta, desired_a = u_desired
            prev_delta = controls[-1][1]
            max_delta_change = constraints.max_steer_rate * dt

            delta = np.clip(desired_delta, prev_delta - max_delta_change, prev_delta + max_delta_change)
            delta = np.clip(delta, -constraints.max_steer, constraints.max_steer)

            accl = np.clip(desired_a, -constraints.max_a_x, constraints.max_a_x)
            current_control = [accl, delta]

            # Check Vehicle Dynamics
            x_dot_check = np.array([x[3]*np.cos(x[2]), x[3]*np.sin(x[2]), x[3]*np.tan(delta)/L, accl])
            next_x_check = x + x_dot_check * dt

            if not constraints.check(next_x_check, controls[-1], current_control, dt):
                return np.array(best_traj_segment), np.array(best_controls_segment), best_dist
            
            x = next_x_check
            trajectory.append(x.copy())
            controls.append(current_control)
            current_dist = np.linalg.norm(x[:2] - x_rand[:2])

            if current_dist < best_dist:
                best_dist = current_dist
                best_traj_segment = list(trajectory)
                best_controls_segment = list(controls)

        return np.array(best_traj_segment), np.array(best_controls_segment), best_dist'''

class Node:

    def __init__(self, state, parent=None, cost=0.0, trajectory=None, controls=None):

        self.state, self.parent, self.cost = state, parent, cost
        self.trajectory_to_parent, self.controls_to_parent = trajectory, controls

class MotionLibrary:
    '''This class handles loading the pre-computed library and provides a fast query interface.
        - Key in the library is (current_steer, current_velocity, relative_yaw_end, v_end)
    '''

    def __init__(self, library_path=DEFAULT_LIBRARY):
        if not os.path.exists(library_path):
            raise FileNotFoundError(f"Motion library not found at '{library_path}'")
        
        print(f"Loading motion library from '{library_path}'")
        with open(library_path, 'rb') as f:
            self.primitives = pickle.load(f)

        self.query_keys = np.array([p['key'][1:] for p in self.primitives])
        self.key_kdtree = KDTree(self.query_keys)
        print(f"Loaded {len(self.primitives)} primitives into the library.")

    #@profile
    def query(self, target_outcome_key, k=5):
        """Finds the k best primitives matching a desired outcome."""
        _, indices = self.key_kdtree.query(target_outcome_key, k=k)
        if k == 1: 
             indices = [indices]
        return [self.primitives[i] for i in indices]
    
class DriveableArea():
    '''
    - The Drivable area cost map includes obstacles as well
    - Cost of obstacles is 10^6
    - Expect input coordinates with origin at bottom left corner
    '''
    def __init__(self, cost_map=None, size_x=12, size_y=12, resolution=0.2):
        self.cost_map = cost_map if cost_map is not None else np.zeros((int(size_y/resolution), int(size_x/resolution)), dtype=int)
        self.resolution = resolution
        self.size_x, self.size_y = self.cost_map.shape # size of cost map ie. cells

    def update_map(self, cost_map):
        if self.cost_map.shape != cost_map.shape: 
            print('Shape missmatch cost map update')
            return
        self.cost_map = cost_map

    def update_obstacles(self, obstacles):
        if obstacles is None: return
        y = np.arange(self.size_y)[:, None]
        x = np.arange(self.size_x)[None, :]
        mask = np.zeros((self.size_y, self.size_x), dtype=bool)

        for center_x, center_y, r in obstacles:
            mask |= ((x-int(center_x/self.resolution))**2 + (y-int(center_y/self.resolution))**2 <= int(r/self.resolution)**2)
        self.cost_map[mask] = 1e6
    
    #@profile
    def get_cost(self, trajectory):
        '''        
        :param trajectory: List of states
        '''
        if trajectory is None: return 0
        
        cost = 0
        for state in trajectory:
            x = int(state[0]/self.resolution)
            y = int(state[1]/self.resolution)
            if 0 <= x < self.size_x and 0 <= y < self.size_y:
                cost += self.cost_map[y, x]
        return cost 


#@profile
def transform_primitive(primitive, start_node_state):
    
    x, y, theta, v = start_node_state
    return transform_primitive_jit(primitive['trajectory'], primitive['value'], x, y, theta, v)
'''def transform_primitive(primitive, start_node_state):
    
    traj = primitive['trajectory'].copy()
    # The library stores the control value, but the old primitive generator stored a history.
    # For compatibility, we create a simple control history.
    controls = np.tile(primitive['value'], (len(traj), 1))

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
    return traj, controls'''


class KinoRRTStar:
    def __init__(self, x_start, x_goal, bounds, constraints, obstacles, driveable_area, max_iter=1500,max_time=1.0, goal_tol=1.5,
                 library_path=DEFAULT_LIBRARY):
        self.start_node = Node(x_start, cost=0.0)
        self.goal_state = x_goal
        self.nodes = [self.start_node]
        self.weights_kd = np.array([1.0, 1.0, 0.7, 0.2])
        self.kdtree = KDTree([self.start_node.state * self.weights_kd])
        self.bounds, self.constraints, self.obstacles = bounds, constraints, obstacles
        self.max_iter, self.goal_tol = max_iter, goal_tol
        self.max_plan_time = max_time
        self.steer_time_max, self.dt = 1.5, 0.1
        self.rewire_gamma = 10
        self.lqr_fallback_threshold = 10

        self.weight_time = 1.2
        self.weight_control = 3#1.75
        self.weight_driveable_area = 0.5
        self.goal_bias = 0.25#0.25
        
        self.motion_library = MotionLibrary(library_path)
        self.driveable_area = DriveableArea(driveable_area)
        
    #@profile
    def is_collision_free(self, trajectory):
        if trajectory is None: 
            return False
            
        # --- FIX: Ensure input is a contiguous float array ---
        if not isinstance(trajectory, np.ndarray):
            trajectory = np.array(trajectory, dtype=np.float64)
        elif trajectory.dtype != np.float64:
            trajectory = trajectory.astype(np.float64)
        
        if len(trajectory) == 0: 
            return False

        return check_collision_jit(
            trajectory, 
            self.obstacles_np, 
            self.bounds['x'][0], self.bounds['x'][1],
            self.bounds['y'][0], self.bounds['y'][1]
        )

    '''def is_collision_free(self, trajectory):
        if trajectory is None: return False
        for i, state in enumerate(trajectory):
            x, y = state[0], state[1]
            if x < self.bounds['x'][0] or x > self.bounds['x'][1] or y < self.bounds['y'][0] or y > self.bounds['y'][1]:
                return False
            for ox, oy, r in self.obstacles:
                if (x - ox)**2 + (y - oy)**2 <= r**2: return False 
                if i == len(trajectory) - 1: continue

                dx = trajectory[i+1][0] - x
                dy = trajectory[i+1][1] - y
                fx = x - ox
                fy = y - oy

                a = dx*dx + dy*dy
                b = 2*(fx*dx + fy*dy)
                c = fx*fx + fy*fy - r*r

                disc = b*b - 4*a*c
                if disc < 0: continue  # no intersection with infinite line

                disc_sqrt = np.sqrt(disc)
                t1 = (-b - disc_sqrt) / (2*a)
                t2 = (-b + disc_sqrt) / (2*a)
                if (0.0 <= t1 <= 1.0) or (0.0 <= t2 <= 1.0):
                    return False  # segment hits circle
        return True '''

    #@profile
    def sample_cost_biased_state(self, max_tries=20, cost_thresh=1e3):
        for _ in range(max_tries):
            x_s = np.random.uniform(self.bounds['x'][0], self.bounds['x'][1])
            y_s = np.random.uniform(self.bounds['y'][0], self.bounds['y'][1])
            theta_s = np.random.uniform(-np.pi, np.pi)
            v_s = np.random.uniform(self.constraints.min_v, self.constraints.max_v)

            ix = int(x_s / self.driveable_area.resolution)
            iy = int(y_s / self.driveable_area.resolution)
            if 0 <= ix < self.driveable_area.size_x and 0 <= iy < self.driveable_area.size_y:
                c = self.driveable_area.cost_map[iy, ix]
                if c < cost_thresh: 
                    return np.array([x_s, y_s, theta_s, v_s])
        # fallback if fail to find low‑cost sample
        return SteerController.sample_full_state(self.bounds, self.constraints.min_v, self.constraints.max_v)



    def plan(self):
        self.obstacles_np = np.array(self.obstacles, dtype=np.float64) 
        if len(self.obstacles_np) == 0:
            self.obstacles_np = np.zeros((0, 3))
    
        self.driveable_area.update_obstacles(self.obstacles)
        count_lib, count_lqr = 0, 0

        closest_node_to_goal = None
        min_dist_to_goal = float('inf')

        start_time = time.time()
        for i in range(self.max_iter):
            print(f"Iteration: {i}", end='\r')
            
            x_rand = self.goal_state if np.random.rand() < self.goal_bias else self.sample_cost_biased_state()
            if not self.is_collision_free([x_rand]): continue

            if i % 50 == 0: self.kdtree = KDTree([n.state * self.weights_kd for n in self.nodes])
            _, nearest_idx = self.kdtree.query(x_rand * self.weights_kd, k=1)
            nearest_node = self.nodes[nearest_idx]

            # Use MotionLibrary for extension 
            best_primitive_traj, best_primitive_controls, best_primitive_dist = None, None, float('inf')
            
            # 1. Formulate a query key based on the desired maneuver
            desired_rel_yaw = np.arctan2(x_rand[1] - nearest_node.state[1], x_rand[0] - nearest_node.state[0]) - nearest_node.state[2]
            desired_rel_yaw = (desired_rel_yaw + np.pi) % (2 * np.pi) - np.pi # Normalize angle
            target_outcome_key = (nearest_node.state[3], desired_rel_yaw, x_rand[3])
            
            # 2. Query the library for the k-best candidate maneuvers
            candidate_primitives = self.motion_library.query(target_outcome_key, k=5)
            
            # 3. Evaluate the candidates
            for primitive in candidate_primitives:
                traj_p, controls_p = transform_primitive(primitive, nearest_node.state)
                if not self.is_collision_free(traj_p):
                    continue

                dist_p = self.distance(traj_p[-1], x_rand)
                drive_cost = self.driveable_area.get_cost(traj_p)
                local_cost = dist_p + 0.0002 * drive_cost

                if local_cost < best_primitive_dist:
                    best_primitive_dist = local_cost
                    best_primitive_traj, best_primitive_controls = traj_p, controls_p


            traj, controls = None, None
            if best_primitive_dist < self.lqr_fallback_threshold:
                traj, controls = best_primitive_traj, best_primitive_controls
                count_lib += 1
            else:
                # 4. Fallback to LQR if library doesn't provide a good match
                adaptive_steer_time = min(self.steer_time_max, (self.distance(nearest_node.state, x_rand) / self.constraints.max_v) * 1.5)
                lqr_traj, lqr_controls, _ = SteerController.steer_lqr(nearest_node.state, x_rand, self.constraints, adaptive_steer_time, self.dt)
                if lqr_traj is not None and len(lqr_traj) > 1 and self.is_collision_free(lqr_traj):
                    traj, controls = lqr_traj, lqr_controls
                    count_lqr += 1

            if traj is None: continue
            
            x_new = traj[-1]
            rewire_radius = self.get_rewire_radius()
            near_indices = self.kdtree.query_ball_point(x_new * self.weights_kd, r=rewire_radius)
            near_nodes = [self.nodes[j] for j in near_indices if j < len(self.nodes)]
            if not near_nodes: near_nodes.append(nearest_node)

            best_parent, best_traj, best_controls = nearest_node, traj, controls
            min_cost = best_parent.cost + self.trajectory_cost(best_traj, best_controls)
            
            # Rewire using LQR
            for near_node in near_nodes:
                traj_to_new, ctrls_to_new, _ = SteerController.steer_lqr(near_node.state, x_new, self.constraints, self.steer_time_max, self.dt)
                if traj_to_new is not None and len(traj_to_new) > 1 and np.linalg.norm(traj_to_new[-1][:2] - x_new[:2]) < 0.8 and self.is_collision_free(traj_to_new):
                    cost = near_node.cost + self.trajectory_cost(traj_to_new, ctrls_to_new)
                    if cost < min_cost:
                        min_cost, best_parent, best_traj, best_controls = cost, near_node, traj_to_new, ctrls_to_new
            
            new_node = Node(x_new, best_parent, min_cost, best_traj, best_controls)
            self.nodes.append(new_node)

            dist_to_goal = self.distance(new_node.state, self.goal_state)
            
            if dist_to_goal < min_dist_to_goal:
                min_dist_to_goal = dist_to_goal
                closest_node_to_goal = new_node
            
            for near_node in near_nodes:
                if near_node is not best_parent:
                    traj_from_new, ctrls_from_new, _ = SteerController.steer_lqr(new_node.state, near_node.state, self.constraints, self.steer_time_max, self.dt)
                    if traj_from_new is not None and len(traj_from_new) > 1 and np.linalg.norm(traj_from_new[-1][:2] - near_node.state[:2]) < 0.8 and self.is_collision_free(traj_from_new):
                        cost_via_new = new_node.cost + self.trajectory_cost(traj_from_new, ctrls_from_new)
                        if cost_via_new < near_node.cost:
                            near_node.parent, near_node.cost = new_node, cost_via_new
                            near_node.trajectory_to_parent, near_node.controls_to_parent = traj_from_new, ctrls_from_new

            if self.distance(new_node.state, self.goal_state, pos_only=True) < self.goal_tol:
                print(f"\nGoal reached at iteration {i}!")
                total_ext = count_lib + count_lqr
                if total_ext > 0: print(f'Library segments : {round(count_lib / total_ext *100, 2)}%')
                print(f'Time : {round(time.time()-start_time, 4)}s')
                return self.get_path_and_controls(new_node)
            
            if i > self.max_iter or time.time() - start_time > self.max_plan_time:
                print(f"\nMax iterations reached.")
                if closest_node_to_goal is not None:
                    print(f"Returning closest path found.")
                    print(f'Time : {round(time.time()-start_time, 4)}s')
                    return self.get_path_and_controls(closest_node_to_goal)
                
        
        print(f"\nFailed to find path in {self.max_iter} iterations.")
        return None

    def distance(self, s1, s2, pos_only=False):
        if pos_only: return np.linalg.norm(s1[:2] - s2[:2])
        error = s1 - s2
        error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
        return np.linalg.norm(error * self.weights_kd)

    def trajectory_cost(self, traj, controls):
        if traj is None or len(traj) <= 1: return float('inf')
        control_effort = np.sum(np.linalg.norm(controls, axis=1)**2)
        time_cost = len(traj) * self.dt
        driveable_area_cost = self.driveable_area.get_cost(traj)
        return self.weight_time * time_cost + self.weight_control * control_effort + self.weight_driveable_area * driveable_area_cost

    def get_rewire_radius(self):
        return min(self.rewire_gamma * (np.log(len(self.nodes) + 1) / (len(self.nodes) + 1))**(1/4), 10)

    def get_path_and_controls(self, end_node):
        path = []
        control = []
        node = end_node
        while node.parent is not None:
            path.insert(0, node.trajectory_to_parent)
            control.insert(0, node.controls_to_parent)
            node = node.parent
        
        return np.concatenate(path, axis=0) if path else np.array([]), np.concatenate(control, axis=0) if control else np.array([])

def warmup_jit():
    print("Compiling JIT functions... (this may take a few seconds)")
    
    # Dummy Data of correct types (float64)
    dummy_state = np.zeros(4)
    dummy_goal = np.zeros(4)
    dummy_K = np.zeros((2, 4))
    dummy_traj = np.zeros((5, 4))
    dummy_obs = np.zeros((1, 3))
    dummy_ctrl = np.zeros(2)
    
    # 1. Warmup Integrator
    integrate_lqr_dynamics(
        dummy_state, dummy_goal, dummy_K, 1.0, 0.1, 
        1.3, 0.5, 10.0, 0.0, 5.0, 5.0, 1.0, 1.0, 1.0, 10.0
    )
    
    # 2. Warmup Collision Checker
    # Ensure strict types match what you pass in code
    check_collision_jit(dummy_traj, dummy_obs, 0.0, 10.0, 0.0, 10.0)
    
    # 3. Warmup Transform
    transform_primitive_jit(dummy_traj, dummy_ctrl, 0.0, 0.0, 0.0, 0.0)
    
    print("JIT Compilation Complete.")


def plot_result(rrt_star, path, start, goal, obstacles, title=None, save_path=None, show=True):
    plt.figure(figsize=(6, 6))

    plt.imshow(
        rrt_star.driveable_area.cost_map,
        origin='lower',
        vmax = 1e4,
        extent=[0, rrt_star.driveable_area.size_x * rrt_star.driveable_area.resolution,
                0, rrt_star.driveable_area.size_y * rrt_star.driveable_area.resolution],
        cmap='Greys',
        alpha=1
    )

    # Plot expanded tree
    for node in rrt_star.nodes:
        if node.parent:
            plt.plot(node.trajectory_to_parent[:, 0],
                    node.trajectory_to_parent[:, 1],
                    color='cyan', linewidth=0.5)

    # Plot final path, start, goal, obstacles
    plt.plot(path[:, 0], path[:, 1], color='b', linewidth=2, label='Final Path')
    plt.plot(start[0], start[1], 'go', markersize=10, label='Start')
    plt.plot(goal[0], goal[1], 'ro', markersize=10, label='Goal')

    for (ox, oy, r) in obstacles:
        circle = plt.Circle((ox, oy), r, color='r', fill=False, linewidth=2)
        plt.gca().add_patch(circle)

    plt.title(title or 'Kinodynamic RRT* with Motion Library and Drivable Area')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.grid(True)
    plt.axis('equal')
    plt.legend()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f"Saved figure to '{save_path}'")
    if show:
        plt.show()
    plt.close()


MAPS = {
    'curved': (maps.curved_map, maps.curved_map_obstacles),
    'straight': (maps.straight_map, maps.straight_map_obstacles),
}


def parse_args():
    parser = argparse.ArgumentParser(description='Kinodynamic RRT* with motion library and drivable-area cost map.')
    parser.add_argument('--map', choices=MAPS.keys(), default='curved', help='Which built-in map to plan on.')
    parser.add_argument('--library', default=DEFAULT_LIBRARY, help='Path to a motion library .pkl file.')
    parser.add_argument('--max-iter', type=int, default=1000, help='Maximum RRT* iterations.')
    parser.add_argument('--max-time', type=float, default=0.3, help='Planning time budget in seconds.')
    parser.add_argument('--goal-tol', type=float, default=1.0, help='Goal position tolerance in metres.')
    parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducible runs.')
    parser.add_argument('--save', default=None, help='Save the resulting plot to this file.')
    parser.add_argument('--no-show', action='store_true', help='Do not open a plot window.')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)

    drivable_area, obstacles = MAPS[args.map]
    drivable_area = drivable_area.copy()  # planner writes obstacles into the cost map

    start = np.array([0, 0, np.deg2rad(45), 0.0])
    goal = np.array([10, 10, np.deg2rad(45), 5.0])
    bounds = {'x': [0, 12], 'y': [0, 12]}
    rrt_star = KinoRRTStar(start, goal, bounds, VehicleDynamicConstraints(), obstacles, drivable_area,
                           max_iter=args.max_iter, max_time=args.max_time, goal_tol=args.goal_tol,
                           library_path=args.library)
    warmup_jit()
    result = rrt_star.plan()

    if result is not None and len(result[0]) > 0:
        path, _ = result
        plot_result(rrt_star, path, start, goal, obstacles, save_path=args.save, show=not args.no_show)
    else:
        print("No path to plot.")
