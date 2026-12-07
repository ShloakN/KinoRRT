import numpy as np
import pickle
from tqdm import tqdm
import os
import argparse

# The VehicleDynamicConstraints class from your RRT implementation.
# This is needed to ensure all generated maneuvers are dynamically feasible.
VEHICLE_PRESETS = {
    # Small autonomous test vehicle (used by kino_rrt_star.py and motion_library.pkl)
    'tr6': dict(
        max_a_x=5.3, max_a_y=5.4, max_v=8.34, min_v=0.5,
        wheelbase=1.3, max_steer=1.04, max_steer_rate=31.4, tire_coff=0.58,
        max_curvature=0.4347,
    ),
    # Dodge Charger (RWD sedan) parameters (used for Dodge_Charger.pkl)
    'charger': dict(
        max_a_x=4.5,            # m/s^2  (~0.46 g longitudinal accel)
        max_a_y=7.8,            # m/s^2  (~0.8 g lateral accel)
        max_v=8.0, min_v=0.2,   # m/s
        wheelbase=2.97,         # meters
        max_steer=0.61,         # rad (~35 degrees wheel angle)
        max_steer_rate=2.61,    # rad/s (~150 deg/s, EPS-limited)
        tire_coff=0.9,          # performance street tire mu
        max_curvature=None,     # derived from max_steer / wheelbase
    ),
}


# The VehicleDynamicConstraints class from the RRT implementation.
# This is needed to ensure all generated maneuvers are dynamically feasible.
class VehicleDynamicConstraints:
    def __init__(self, vehicle='charger'):
        p = VEHICLE_PRESETS[vehicle]
        self.max_a_x = p['max_a_x']
        self.max_a_y = p['max_a_y']
        self.max_v = p['max_v']
        self.min_v = p['min_v']
        self.wheelbase = p['wheelbase']
        self.max_steer = p['max_steer']
        self.max_steer_rate = p['max_steer_rate']
        self.tire_coff = p['tire_coff']
        self.friction_circle = self.tire_coff * 9.81

        # Curvature limits
        self.max_curvature = p['max_curvature'] if p['max_curvature'] is not None else self.max_steer / self.wheelbase
        self.max_curvature_rate = self.max_steer_rate / self.wheelbase


    def check(self, state, control_prev, control, t):
        if t <= 1e-6:
            return False
        v = state[3]
        a, delta = control
        if not (self.min_v <= v <= self.max_v):
            return False
        
        # In this generator, the previous control is based on a constant command,
        # so steer_rate check needs careful handling. We assume the command can be applied instantly
        # from a neutral previous state for simplicity.
        steer_rate = abs(delta - control_prev[1]) / t
        if abs(delta) > self.max_steer or steer_rate > self.max_steer_rate:
            return False

        k = np.tan(delta) / self.wheelbase
        k_prev = np.tan(control_prev[1]) / self.wheelbase
        k_rate = abs(k - k_prev) / t
        a_y = v**2 * k

        if abs(k) > self.max_curvature or k_rate > self.max_curvature_rate:
            return False
        if abs(a) > self.max_a_x or abs(a_y) > self.max_a_y:
            return False
        if np.sqrt(a**2 + a_y**2) > self.friction_circle:
            return False
        return True

def generate_motion_library(
    output_filename="motion_library.pkl",
    velocities_n=100, 
    steers_n=21, 
    accels_n=15, 
    sim_horizon=1.5, 
    sim_dt=0.1,
    vehicle='charger'):
    """
    Generates an offline library of dynamically feasible motion primitives.
    """
    constraints = VehicleDynamicConstraints(vehicle)
    motion_library = []

    # --- 1. Define the grid of initial states and controls to explore ---
    # More points (higher 'n' values) will create a richer library but take longer to generate.
    initial_velocities = np.linspace(constraints.min_v, constraints.max_v, num=velocities_n)
    applied_steers = np.linspace(-constraints.max_steer, constraints.max_steer, num=steers_n)
    applied_accelerations = np.linspace(-constraints.max_a_x, constraints.max_a_x, num=accels_n)

    print("Starting motion library generation...")
    print(f"Vehicle preset: {vehicle}")
    print(f"Configuration: {velocities_n} velocities, {steers_n} steer angles, {accels_n} accelerations.")
    print(f"Total maneuvers to simulate: {velocities_n * steers_n * accels_n}")

    # Use tqdm for a progress bar, as this is a long process.
    for v_start in tqdm(initial_velocities, desc="Velocities"):
        for steer_cmd in applied_steers:
            for accl_cmd in applied_accelerations:
                
                # --- 2. Simulate a single maneuver ---
                # Initial state is normalized: at origin, facing forward, with the start velocity.
                state = np.array([0.0, 0.0, 0.0, v_start])
                
                # The control input is constant for the duration of the maneuver.
                control = np.array([accl_cmd, steer_cmd])

                # Store the resulting trajectory and controls
                trajectory = [state.copy()]
                controls_history = [np.array([0.0, 0.0])] # Assume starting from zero control
                
                is_valid_maneuver = True
                num_steps = int(sim_horizon / sim_dt)

                for _ in range(num_steps):
                    prev_state = state.copy()
                    prev_control = controls_history[-1]

                    # Propagate using the kinematic bicycle model
                    x_dot = np.array([
                        prev_state[3] * np.cos(prev_state[2]),          # dx/dt
                        prev_state[3] * np.sin(prev_state[2]),          # dy/dt
                        prev_state[3] * np.tan(steer_cmd) / constraints.wheelbase, # d(yaw)/dt
                        accl_cmd                                        # dv/dt
                    ])
                    state = prev_state + x_dot * sim_dt
                    
                    # --- 3. Check for constraint violations ---
                    if not constraints.check(state, prev_control, control, sim_dt):
                        is_valid_maneuver = False
                        break
                    
                    trajectory.append(state.copy())
                    controls_history.append(control.copy())

                # --- 4. If valid, compute key and value and add to library ---
                if is_valid_maneuver:
                    start_state = trajectory[0]
                    end_state = trajectory[-1]
                    
                    # The key describes the initial state and the resulting change.
                    key = (
                        steer_cmd,                          # steer: Current steer command
                        v_start,                            # velocity: Current velocity
                        end_state[2] - start_state[2],      # relative_yaw_to_next_state
                        end_state[3]                       # velocity_on_next_state
                    )

                    # The value is the control input that achieves this.
                    value = control
                    
                    motion_library.append({
                        'key': key, 
                        'value': value,
                        # Optional: store the full trajectory for more advanced uses (e.g., collision checking)
                        'trajectory': np.array(trajectory)
                    })

    # --- 5. Save the completed library to a file ---
    if motion_library:
        print(f"\nGenerated {len(motion_library)} valid maneuvers.")
        with open(output_filename, 'wb') as f:
            pickle.dump(motion_library, f)
        print(f"Motion library saved to '{output_filename}' ({os.path.getsize(output_filename)/1e6:.2f} MB)")
    else:
        print("\nNo valid maneuvers were generated. Check constraints or simulation parameters.")
    
    return motion_library

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate an offline motion-primitive library.')
    parser.add_argument('--vehicle', choices=VEHICLE_PRESETS.keys(), default='charger', help='Vehicle parameter preset.')
    parser.add_argument('--output', default=None, help='Output .pkl file (default: motion_libraries/<vehicle>.pkl).')
    parser.add_argument('--velocities', type=int, default=20, help='Number of initial velocities in the grid.')
    parser.add_argument('--steers', type=int, default=21, help='Number of steering commands in the grid.')
    parser.add_argument('--accels', type=int, default=15, help='Number of acceleration commands in the grid.')
    parser.add_argument('--horizon', type=float, default=1.5, help='Primitive duration in seconds.')
    parser.add_argument('--dt', type=float, default=0.1, help='Integration step in seconds.')
    args = parser.parse_args()

    out = args.output or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'motion_libraries', f'{args.vehicle}.pkl')
    generate_motion_library(
        output_filename=out,
        velocities_n=args.velocities,
        steers_n=args.steers,
        accels_n=args.accels,
        sim_horizon=args.horizon,
        sim_dt=args.dt,
        vehicle=args.vehicle,
    )
