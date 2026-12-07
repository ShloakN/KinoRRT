'''
Receding-horizon (closed-loop) planning with Kinodynamic RRT*.

The planner is re-run from the vehicle's current state every control step,
the first control of the new plan is applied to a kinematic bicycle model,
and the result is animated.

Updates:
- Implements RealTimeKinoRRTStar to reuse heavy resources (MotionLibrary).
- Integrates VehicleState, VehicleControl, and EnvironmentMap for modular data handling.
- Implements a closed-loop simulation.
'''

import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from kino_rrt_star import KinoRRTStar, VehicleDynamicConstraints, DriveableArea, MotionLibrary, Node

# --- Optional: Mock Dependencies if files are missing ---
try:
    import maps
    HAS_MAPS = True
except ImportError:
    HAS_MAPS = False
    print("maps module not found. Using default map.")

class MockMaps:
    '''Fallback map if maps.py is missing'''
    curved_map = np.zeros((60, 60)) # 12m x 12m with 0.2 res
    curved_map_obstacles = np.array([
        [6.0, 6.0, 1.0],
        [3.0, 8.0, 0.8],
        [9.0, 4.0, 0.8]
    ])

# --- Data Classes ---

class VehicleState():
    '''
    Standardized State Container: (timestamp, x, y, yaw, velocity, steer)
    '''
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.velocity = 0.0
        self.steer = 0.0
        self.timestamp = time.time()

    def update(self, x, y, yaw, velocity, steer):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.velocity = velocity
        self.steer = steer
        self.timestamp = time.time()

    def get_state(self):
        return np.array([self.x, self.y, self.yaw, self.velocity])

class VehicleControl():
    '''
    Standardized Control Container: (timestamp, accl, steer)
    '''
    def __init__(self):
        self.accl = 0.0
        self.steer = 0.0
        self.timestamp = time.time()

    def update(self, accl, steer):
        self.accl = accl
        self.steer= steer
        self.timestamp = time.time()

    def get_control(self):
        return np.array([self.accl, self.steer])

class EnvironmentMap():
    '''
    Standardized Map Container
    '''
    def __init__(self, range_x, range_y, resol_x, resol_y):
        self.range_x = range_x
        self.range_y = range_y
        self.resol_x = resol_x
        self.resol_y = resol_y
        self.timestamp = 0
        self.costmap = None
        self.obstacles = None

    def update(self, costmap, obstacles):
        self.costmap = costmap
        self.obstacles = obstacles
        self.timestamp = time.time()


class RealTimeKinoRRTStar(KinoRRTStar):
    '''
    Subclass to allow injecting a pre-loaded MotionLibrary.
    '''
    def __init__(self, x_start, x_goal, bounds, constraints, obstacles, driveable_area, motion_library, max_iter=200, max_time=0.2):
        # Bypass parent init to control MotionLibrary instantiation
        self.start_node = Node(x_start, cost=0.0)
        self.goal_state = x_goal
        self.nodes = [self.start_node]
        self.weights_kd = np.array([1.0, 1.0, 0.7, 0.2])
        
        # Initialize KDTree
        from scipy.spatial import KDTree
        self.kdtree = KDTree([self.start_node.state * self.weights_kd])
        
        self.bounds, self.constraints, self.obstacles = bounds, constraints, obstacles
        self.max_iter = max_iter
        self.max_plan_time = max_time
        self.goal_tol = 1.5
        
        # Parameters
        self.steer_time_max, self.dt = 1.5, 0.1
        self.rewire_gamma = 10
        self.lqr_fallback_threshold = 10
        self.weight_time = 1.2
        self.weight_control = 3
        self.weight_driveable_area = 0.5
        self.goal_bias = 0.2
        
        # Use injected library
        self.motion_library = motion_library
        self.driveable_area = DriveableArea(driveable_area)


class Simulator:
    '''
    Simulates vehicle dynamics using VehicleState, VehicleControl, and EnvironmentMap.
    '''
    def __init__(self, start_state_vals, goal_state_vals, env_map, bounds, headless=False):
        # Initialize Data Classes
        self.v_state = VehicleState()
        self.v_state.update(*start_state_vals, 0.0) # x, y, yaw, v, steer
        
        self.v_control = VehicleControl()
        
        self.env_map = env_map
        self.goal = np.array(goal_state_vals, dtype=float)
        self.bounds = bounds
        
        self.constraints = VehicleDynamicConstraints()
        self.dt = 0.1
        
        # History for plotting
        self.traj_x = [self.v_state.x]
        self.traj_y = [self.v_state.y]
        
        # Visualization setup
        self.headless = headless
        self.frames = []
        if not headless:
            plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        
    def step(self, control_vals):
        '''
        Apply control [acc, steer] using Kinematic Bicycle Model
        '''
        # Update Control Object
        self.v_control.update(control_vals[0], control_vals[1])
        
        acc = self.v_control.accl
        steer = self.v_control.steer
        
        x = self.v_state.x
        y = self.v_state.y
        yaw = self.v_state.yaw
        v = self.v_state.velocity
        L = self.constraints.wheelbase
        
        # Dynamics
        x_new = x + v * np.cos(yaw) * self.dt
        y_new = y + v * np.sin(yaw) * self.dt
        yaw_new = yaw + v * np.tan(steer) / L * self.dt
        v_new = v + acc * self.dt
        
        # Update State Object
        self.v_state.update(x_new, y_new, yaw_new, v_new, steer)
        
        # Log history
        self.traj_x.append(x_new)
        self.traj_y.append(y_new)

    def render(self, planned_path=None):
        '''
        Visualize using data from state/map objects.
        '''
        self.ax.clear()
        
        # Draw drivable-area cost map (white = road, grey = off-road)
        if self.env_map.costmap is not None:
            self.ax.imshow(self.env_map.costmap, origin='lower', vmax=1e4, cmap='Greys',
                           extent=[0, self.env_map.costmap.shape[1] * self.env_map.resol_x,
                                   0, self.env_map.costmap.shape[0] * self.env_map.resol_y])

        # Draw Map Bounds
        self.ax.set_xlim(self.bounds['x'])
        self.ax.set_ylim(self.bounds['y'])
        
        # Draw Obstacles from EnvironmentMap
        if self.env_map.obstacles is not None:
            for (ox, oy, r) in self.env_map.obstacles:
                circle = plt.Circle((ox, oy), r, color='k', alpha=0.5)
                self.ax.add_patch(circle)
            
        # Draw Goal
        self.ax.plot(self.goal[0], self.goal[1], 'r*', markersize=15, label='Goal')
        
        # Draw Planned Path
        if planned_path is not None and len(planned_path) > 0:
            self.ax.plot(planned_path[:, 0], planned_path[:, 1], 'g-', linewidth=2, alpha=0.6, label='Planned Path')
            
        # Draw Vehicle History
        self.ax.plot(self.traj_x, self.traj_y, 'b--', linewidth=1, alpha=0.5)
        
        # Draw Current Vehicle
        self.ax.plot(self.v_state.x, self.v_state.y, 'bo', markersize=8, label='Ego')
        arrow_len = 0.8
        self.ax.arrow(self.v_state.x, self.v_state.y, 
                      arrow_len * np.cos(self.v_state.yaw), arrow_len * np.sin(self.v_state.yaw), 
                      head_width=0.3, color='b')
        
        self.ax.set_title(f"Simulating... V: {self.v_state.velocity:.2f} m/s")
        self.ax.legend(loc='upper right')
        self.ax.grid(True)
        if self.headless:
            self.fig.canvas.draw()
        else:
            plt.pause(0.001)

    def capture_frame(self):
        '''Grab the current figure as a PIL image (used for GIF export).'''
        from PIL import Image
        self.fig.canvas.draw()
        w, h = self.fig.canvas.get_width_height()
        buf = np.asarray(self.fig.canvas.buffer_rgba())
        self.frames.append(Image.fromarray(buf[:h, :w, :3].copy()).resize((w * 3 // 4, h * 3 // 4)))

    def save_gif(self, path, frame_ms=100):
        if not self.frames:
            print("No frames captured, GIF not written.")
            return
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:], duration=frame_ms, loop=0)
        print(f"Saved animation with {len(self.frames)} frames to '{path}'")

def get_controls_safe(planner, current_state_obj, wheelbase=1.3):
    '''
    Runs planner and extracts controls safely.
    '''
    # 1. Get Raw Plan
    plan_result = planner.plan()
    
    path, controls_from_plan = None, None
    if plan_result is not None:
        if isinstance(plan_result, tuple):
            path = plan_result[0]
            if len(plan_result) > 1: controls_from_plan = plan_result[1]
        else:
            path = plan_result

    # 2. Check Validity
    if path is None or len(path) <= 1:
        return np.array([-1.0, 0.0]), None # Brake
        
    # 3. Extract Control
    # If the planner returned valid controls, use the first one
    if controls_from_plan is not None and len(controls_from_plan) > 0:
        return controls_from_plan[0], path
        
    # 4. Fallback: Infer control from state change (if planner didn't return controls)
    current_state_arr = current_state_obj.get_state()
    next_state = path[1]
    
    dt = 0.1
    d_yaw = next_state[2] - current_state_arr[2]
    dv = next_state[3] - current_state_arr[3]
    v = current_state_arr[3]
    # yaw_dot = v/L * tan(steer)
    yaw_dot = d_yaw / dt
    if abs(v) > 0.1:
        steer = np.arctan(yaw_dot * wheelbase / v)
    else:
        steer = 0.0
        
    acc = dv / dt
    return np.array([acc, steer]), path

def run_simulation(save_gif=None, headless=False, max_steps=500, seed=None):
    if seed is not None:
        np.random.seed(seed)

    # 1. Setup Map Data
    if HAS_MAPS:
        raw_costmap = maps.curved_map.copy()
        raw_obstacles = maps.curved_map_obstacles
    else:
        raw_costmap = MockMaps.curved_map
        raw_obstacles = MockMaps.curved_map_obstacles
        
    env_map = EnvironmentMap(12, 12, 0.2, 0.2)
    env_map.update(raw_costmap, raw_obstacles)
        
    bounds = {'x': [0, 12], 'y': [0, 12]}
    
    # 2. Setup Start/Goal
    start_vals = [1.0, 1.0, np.deg2rad(45), 0.0] # x, y, yaw, v
    goal_vals = [10.0, 10.0, np.deg2rad(45), 0.0]
    
    # 3. Pre-load Motion Library
    print("Loading Motion Library...")
    try:
        motion_lib = MotionLibrary()
    except Exception as e:
        print(f"Could not load MotionLibrary ({e}). Using LQR fallback.")
        motion_lib = None

    constraints = VehicleDynamicConstraints()
    
    # 4. Initialize Simulator
    sim = Simulator(start_vals, goal_vals, env_map, bounds, headless=headless)
    
    print("Starting Simulation Loop...")
    fail_count = 0
    
    try:
        for _ in range(max_steps):
            # Check Goal
            curr_pos = np.array([sim.v_state.x, sim.v_state.y])
            dist = np.linalg.norm(curr_pos - sim.goal[:2])
            
            if dist < 1.0:
                print("Goal Reached!")
                sim.step([-2.0, 0.0]) # Brake
                sim.render(None)
                if save_gif: sim.capture_frame()
                break
            
            # Initialize Planner with current state object
            planner = RealTimeKinoRRTStar(
                sim.v_state.get_state(), # Pass numpy array state
                sim.goal, 
                bounds, constraints, 
                sim.env_map.obstacles, 
                sim.env_map.costmap, 
                motion_lib, 
                max_iter=200, max_time=0.2
            )
            
            # Plan & Execute
            start_time = time.time()
            control, valid_path = get_controls_safe(planner, sim.v_state, constraints.wheelbase)
            
            if valid_path is not None:
                fail_count = 0
                sim.step(control)
                sim.render(valid_path)
            else:
                fail_count += 1
                print(f"No path found ({fail_count})! Braking...")
                sim.step([-1.0, 0.0])
                sim.render(None)
                
            if save_gif: sim.capture_frame()

            if fail_count > 20:
                print("Stuck for too long. Aborting.")
                break
            
    except KeyboardInterrupt:
        print("Simulation stopped by user.")

    if save_gif:
        sim.save_gif(save_gif)
    plt.close('all')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Closed-loop receding-horizon planning with Kinodynamic RRT*.')
    parser.add_argument('--save-gif', default=None, help='Write the animation to this GIF file.')
    parser.add_argument('--headless', action='store_true', help='Run without opening a window (use with --save-gif).')
    parser.add_argument('--max-steps', type=int, default=500, help='Maximum simulation steps.')
    parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducible runs.')
    args = parser.parse_args()
    run_simulation(save_gif=args.save_gif, headless=args.headless, max_steps=args.max_steps, seed=args.seed)
