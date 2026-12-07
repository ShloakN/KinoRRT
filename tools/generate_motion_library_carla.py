# Requires a running CARLA simulator (https://carla.org) and its Python API.
import carla
import numpy as np
import pickle
import time
from tqdm import tqdm
import os

# ================= Vehicle Constraints =================
class VehicleDynamicConstraints:
    def __init__(self):
        self.max_a_x = 4.5
        self.max_a_y = 7.8
        self.max_v = 8.0
        self.min_v = 0.2
        self.wheelbase = 2.97
        self.max_steer = 0.61
        self.max_steer_rate = 6.0
        self.tire_coff = 0.9
        self.friction_circle = self.tire_coff * 9.81
        self.max_curvature = self.max_steer / self.wheelbase
        self.max_curvature_rate = self.max_steer_rate / self.wheelbase

    def check(self, v, a, steer):
        if not (self.min_v <= v <= self.max_v):
            return False
        if abs(steer) > self.max_steer:
            return False
        if abs(a) > self.max_a_x:
            return False
        return True

# ================= CARLA Helpers =================
def connect_carla():
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    world_settings = world.get_settings()
    world_settings.synchronous_mode = True
    world_settings.fixed_delta_seconds = 0.05
    world.apply_settings(world_settings)
    return client, world

def spawn_vehicle(world):
    blueprint = world.get_blueprint_library().filter("vehicle.dodge.charger_2020")[0]
    spawn_point = carla.Transform(
        carla.Location(x=0, y=0, z=1.0),
        carla.Rotation(yaw=0)
    )
    vehicle = world.spawn_actor(blueprint, spawn_point)
    return vehicle

def reset_vehicle(vehicle):
    vehicle.set_transform(
        carla.Transform(carla.Location(x=0, y=0, z=1.0), carla.Rotation(yaw=0))
    )
    vehicle.set_target_velocity(carla.Vector3D(0, 0, 0))
    vehicle.apply_control(carla.VehicleControl(throttle=0, brake=1))
    time.sleep(0.1)

# ================= Motion Library Generator =================
def generate_motion_library_carla(
    output_filename="carla_motion_library.pkl",
    velocities_n=20,
    steers_n=21,
    accels_n=15,
    sim_horizon=1.5
):
    constraints = VehicleDynamicConstraints()
    client, world = connect_carla()
    vehicle = spawn_vehicle(world)

    dt = world.get_settings().fixed_delta_seconds
    steps = int(sim_horizon / dt)

    velocities = np.linspace(constraints.min_v, constraints.max_v, velocities_n)
    steers = np.linspace(-constraints.max_steer, constraints.max_steer, steers_n)
    accels = np.linspace(-constraints.max_a_x, constraints.max_a_x, accels_n)

    motion_library = []

    try:
        for v0 in tqdm(velocities, desc="Velocities"):
            for steer in steers:
                for accel in accels:
                    reset_vehicle(vehicle)

                    # Initial velocity
                    vehicle.set_target_velocity(
                        carla.Vector3D(x=v0, y=0, z=0)
                    )

                    trajectory = []
                    valid = True

                    for _ in range(steps):
                        throttle = np.clip(accel / constraints.max_a_x, 0, 1)
                        brake = np.clip(-accel / constraints.max_a_x, 0, 1)

                        vehicle.apply_control(
                            carla.VehicleControl(
                                throttle=throttle,
                                steer=steer / constraints.max_steer,
                                brake=brake
                            )
                        )

                        world.tick()

                        transform = vehicle.get_transform()
                        velocity = vehicle.get_velocity()
                        v = np.linalg.norm([velocity.x, velocity.y])

                        if not constraints.check(v, accel, steer):
                            valid = False
                            break

                        trajectory.append([
                            transform.location.x,
                            transform.location.y,
                            np.deg2rad(transform.rotation.yaw),
                            v
                        ])

                    if valid and len(trajectory) > 5:
                        traj = np.array(trajectory)

                        key = (
                            steer,
                            v0,
                            traj[-1, 2] - traj[0, 2],
                            traj[-1, 3]
                        )

                        value = np.array([accel, steer])

                        motion_library.append({
                            "key": key,
                            "value": value,
                            "trajectory": traj
                        })

    finally:
        vehicle.destroy()

    with open(output_filename, "wb") as f:
        pickle.dump(motion_library, f)

    print(f"Saved {len(motion_library)} CARLA motion primitives → {output_filename}")
    return motion_library

# ================= Run =================
if __name__ == "__main__":
    generate_motion_library_carla(
        output_filename="Dodge_Charger_CARLA.pkl",
        velocities_n=10,
        steers_n=15,
        accels_n=10
    )
