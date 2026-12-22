from pathlib import Path
import json
from math import cos, radians

from rival_hub.environment.sumo.env import default_config, sample_positions_in_circle
from rival_hub.multi_agent_algorithm.inference import find_checkpoint, load_actors
from rival_hub.multi_agent_algorithm.normalise import normalise_obs
import mujoco
import jax
import jax.numpy as jp
from mujoco_playground._src import mjx_env


class Sumo_Play:
    """Environment to evaluate the sumo policies of both agents"""

    def __init__(self, run_dir=None):
        self._xml_path = "rival_hub/environment/sumo/model.xml"
        self.mj_model  = mujoco.MjModel.from_xml_path(self._xml_path)
        with open("rival_hub/environment/sumo/options.json") as f:
            options = json.load(f)

        self.sim_dt  = options["engine"]["sim_dt"]
        self.ctrl_dt = options["engine"]["ctrl_dt"]
        self.mj_model.opt.timestep = self.sim_dt

        config = default_config()
        self.mj_model.opt.iterations    = config.iterations
        self.mj_model.opt.ls_iterations = config.ls_iterations
        self.skipped_frames = round(self.ctrl_dt / self.sim_dt)

        self.episode_length = options["ppo"]["episode_length"]
        self.episode_steps = 0
        self.fallen_ticks = 0

        self.checkpoint_path = find_checkpoint(Path("rival_hub/models/sumo"), run_dir)
        self.load_checkpoint()

        # Environment constants
        arena = self.mj_model.geom("sumo_arena")
        self._arena_height          = arena.pos[2] + arena.size[1]
        self._ray_max_distance      = 5.0
        self._ray_distance_scale    = 3.0
        self._red_humanoid_site_id  = self.mj_model.site("red_humanoid").id
        self._blue_humanoid_site_id = self.mj_model.site("blue_humanoid").id

        self._radius       = 2
        self._spawn_radius = self._radius - 0.5
        self._min_height   = 0.5
        self._min_upright_alignment = cos(radians(70.0))
        self._fallen_tick_limit     = 100

        red_humanoid_raycast_ids = []
        blue_humanoid_raycast_ids = []

        red_humanoid_joint_names  = []
        blue_humanoid_joint_names = []
        for joint_id in range(self.mj_model.njnt):
            joint_name = self.mj_model.joint(joint_id).name
            if "red" in joint_name and "root" not in joint_name:
                red_humanoid_joint_names.append(joint_name)
            if "blue" in joint_name and "root" not in joint_name:
                blue_humanoid_joint_names.append(joint_name)

        self._red_humanoid_joint_position_ids  = mjx_env.get_qpos_ids(self.mj_model, red_humanoid_joint_names)
        self._red_humanoid_joint_velocity_ids  = mjx_env.get_qvel_ids(self.mj_model, red_humanoid_joint_names)
        self._blue_humanoid_joint_position_ids = mjx_env.get_qpos_ids(self.mj_model, blue_humanoid_joint_names)
        self._blue_humanoid_joint_velocity_ids = mjx_env.get_qvel_ids(self.mj_model, blue_humanoid_joint_names)

        # Collect raycast sensor data indices for each humanoid.
        for sensor_id in range(self.mj_model.nsensor):
            sensor_name = self.mj_model.sensor(sensor_id).name
            sensor_type = self.mj_model.sensor_type[sensor_id]
            adr = self.mj_model.sensor_adr[sensor_id]
            dim = self.mj_model.sensor_dim[sensor_id]
            data_indices = range(adr, adr + dim)

            is_rangefinder = (sensor_type == mujoco.mjtSensor.mjSENS_RANGEFINDER)
            if "ray" in sensor_name and is_rangefinder:
                if "red" in sensor_name:
                    red_humanoid_raycast_ids.extend(data_indices)

                if "blue" in sensor_name:
                    blue_humanoid_raycast_ids.extend(data_indices)

        self._red_humanoid_raycast_ids   = jp.array(red_humanoid_raycast_ids)
        self._blue_humanoid_raycast_ids  = jp.array(blue_humanoid_raycast_ids)

        self._start_pose = jp.array(self.mj_model.keyframe("home").qpos)

    def load_checkpoint(self):
        path = self.checkpoint_path
        self._actors, self._actor_params, self._actor_normalisers = load_actors(path)
        print(f"Loaded {path.parent.name}/{path.name}")

    # Resets the environment to an initial state
    def reset(self, data: mujoco.MjData, rng: jax.Array) -> tuple[mujoco.MjData, jax.Array]:
        # Reset controls, forces and pose for a repeatable spawn.
        mujoco.mj_resetData(self.mj_model, data)
        self.episode_steps = 0
        self.fallen_ticks = 0
        rng, spawn_key = jax.random.split(rng)

        # Sample independent positions, rejecting when humanoids are less than 0.5 m apart
        _, sampled_radius, sampled_theta = sample_positions_in_circle(spawn_key, radius=self._spawn_radius)
        x1 = sampled_radius[0] * jp.cos(sampled_theta[0])
        y1 = sampled_radius[0] * jp.sin(sampled_theta[0])
        x2 = sampled_radius[1] * jp.cos(sampled_theta[1])
        y2 = sampled_radius[1] * jp.sin(sampled_theta[1])
        z  = self._start_pose[2]

        # Face the arena centre from each sampled root position
        azimuth = jp.array([jp.arctan2(-y1, -x1), jp.arctan2(-y2, -x2)])
        red_orientation  = jp.array([jp.cos(azimuth[0] / 2), 0, 0, jp.sin(azimuth[0] / 2)])
        blue_orientation = jp.array([jp.cos(azimuth[1] / 2), 0, 0, jp.sin(azimuth[1] / 2)])

        red_humanoid_pose  = jp.concatenate([jp.array([x1, y1, z]), red_orientation])
        blue_humanoid_pose = jp.concatenate([jp.array([x2, y2, z]), blue_orientation])

        red_humanoid_joint_positions  = self._start_pose[self._red_humanoid_joint_position_ids]
        blue_humanoid_joint_positions = self._start_pose[self._blue_humanoid_joint_position_ids]

        red_humanoid_qpos  = jp.concatenate([red_humanoid_pose, red_humanoid_joint_positions])
        blue_humanoid_qpos = jp.concatenate([blue_humanoid_pose, blue_humanoid_joint_positions])

        qpos = jp.concatenate([red_humanoid_qpos, blue_humanoid_qpos])
        qvel = jp.zeros((self.mj_model.nv,))

        data.qpos[:] = qpos
        data.qvel[:] = qvel
        data.qacc_warmstart[:] = 0.0
        data.qfrc_actuator[:] = 0.0
        data.ctrl[:] = 0.0
        return data, rng

    def step(self, model, data:mujoco.MjData, rng):
        next_rng = jax.random.split(rng, 3)[0]

        red_obs, blue_obs = self._calculate_obs(data)
        red_normalised_obs  = normalise_obs(red_obs, self._actor_normalisers["red"])
        blue_normalised_obs = normalise_obs(blue_obs, self._actor_normalisers["blue"])

        red_actions  = self._actors["red"].apply(self._actor_params["red"], red_normalised_obs)
        blue_actions = self._actors["blue"].apply(self._actor_params["blue"], blue_normalised_obs)
        data.ctrl[:] = self.preprocess_actions(jp.concatenate([red_actions, blue_actions]))

        # Step the environment
        mujoco.mj_step(model, data, nstep=self.skipped_frames)

        # Refresh the torso poses before checking for falls.
        mujoco.mj_kinematics(model, data)
        self.episode_steps += 1
        if self._has_fallen(data):
            self.fallen_ticks += 1

        time_up = self.episode_steps >= self.episode_length
        fall_limit = self.fallen_ticks >= self._fallen_tick_limit
        return model, data, next_rng, time_up or fall_limit

    def _has_fallen(self, data: mujoco.MjData) -> bool:
        torso_sites = [self._red_humanoid_site_id, self._blue_humanoid_site_id]
        heights     = data.site_xpos[torso_sites, 2] - self._arena_height
        upright     = data.site_xmat[torso_sites, 8]
        if (heights < self._min_height).any() or (upright < self._min_upright_alignment).any():
            return True

        red_body_contacts       = data.sensor("red_humanoid_arena_contact").data[0]
        red_left_foot_contacts  = data.sensor("red_humanoid_left_foot_floor_contact").data[0]
        red_right_foot_contacts = data.sensor("red_humanoid_right_foot_floor_contact").data[0]
        red_non_foot_contact    = red_body_contacts > red_left_foot_contacts + red_right_foot_contacts

        blue_body_contacts       = data.sensor("blue_humanoid_arena_contact").data[0]
        blue_left_foot_contacts  = data.sensor("blue_humanoid_left_foot_floor_contact").data[0]
        blue_right_foot_contacts = data.sensor("blue_humanoid_right_foot_floor_contact").data[0]
        blue_non_foot_contact    = blue_body_contacts > blue_left_foot_contacts + blue_right_foot_contacts

        return bool(red_non_foot_contact or blue_non_foot_contact)

    def _calculate_obs(self, data: mujoco.MjData) -> tuple[jp.ndarray, jp.ndarray]:
        # Get the local base linear velocity of both humanoids
        red_humanoid_linvel  = data.sensor("red_humanoid_local_linear_velocity").data
        blue_humanoid_linvel = data.sensor("blue_humanoid_local_linear_velocity").data

        # Get the local base angular velocity of both humanoids
        red_humanoid_angvel  = data.sensor("red_humanoid_local_angular_velocity").data
        blue_humanoid_angvel = data.sensor("blue_humanoid_local_angular_velocity").data

        # Joint angles for both humanoids
        red_humanoid_joint_positions  = data.qpos[self._red_humanoid_joint_position_ids]
        blue_humanoid_joint_positions = data.qpos[self._blue_humanoid_joint_position_ids]

        # Joint velocities for both humanoid
        red_humanoid_joint_velocities  = data.qvel[self._red_humanoid_joint_velocity_ids]
        blue_humanoid_joint_velocities = data.qvel[self._blue_humanoid_joint_velocity_ids]

        # projected_gravity for each humanoid
        red_humanoid_gravity  = -data.sensor("red_humanoid_world_up_local").data
        blue_humanoid_gravity = -data.sensor("blue_humanoid_world_up_local").data

        # Foot and hand contact and force observations
        blue_humanoid_foot_contact = jp.array([
            data.sensor("blue_humanoid_left_foot_floor_contact").data[0] > 0,
            data.sensor("blue_humanoid_right_foot_floor_contact").data[0] > 0,
        ])
        red_humanoid_foot_contact = jp.array([
            data.sensor("red_humanoid_left_foot_floor_contact").data[0] > 0,
            data.sensor("red_humanoid_right_foot_floor_contact").data[0] > 0,
        ])
        red_humanoid_foot_forces = jp.concatenate([
            data.sensor("red_humanoid_left_foot_contact_force").data,
            data.sensor("red_humanoid_right_foot_contact_force").data,
        ])
        blue_humanoid_foot_forces = jp.concatenate([
            data.sensor("blue_humanoid_left_foot_contact_force").data,
            data.sensor("blue_humanoid_right_foot_contact_force").data,
        ])
        red_hand_contact = jp.array([
            data.sensor("red_humanoid_left_hand_opponent_contact").data[0] > 0,
            data.sensor("red_humanoid_right_hand_opponent_contact").data[0] > 0,
        ])
        blue_hand_contact = jp.array([
            data.sensor("blue_humanoid_left_hand_opponent_contact").data[0] > 0,
            data.sensor("blue_humanoid_right_hand_opponent_contact").data[0] > 0,
        ])

        red_humanoid_raycast_distances  = jp.asarray(data.sensordata[self._red_humanoid_raycast_ids])
        red_humanoid_raycast_obs = jp.where(
            (red_humanoid_raycast_distances >= 0.0) & (red_humanoid_raycast_distances <= self._ray_max_distance),
            jp.tanh(red_humanoid_raycast_distances / self._ray_distance_scale),
            1.0,
        )
        blue_humanoid_raycast_distances = jp.asarray(data.sensordata[self._blue_humanoid_raycast_ids])
        blue_humanoid_raycast_obs = jp.where(
            (blue_humanoid_raycast_distances >= 0.0) & (blue_humanoid_raycast_distances <= self._ray_max_distance),
            jp.tanh(blue_humanoid_raycast_distances / self._ray_distance_scale),
            1.0,
        )

        time_remaining = jp.atleast_1d(jp.clip(1.0 - self.episode_steps / self.episode_length, 0.0, 1.0))
        # red_center_relative_position  = data.sensor("red_humanoid_center_relative_position").data
        # blue_center_relative_position = data.sensor("blue_humanoid_center_relative_position").data


        red_humanoid_obs = jp.concatenate([
            red_humanoid_linvel,
            red_humanoid_angvel,
            red_humanoid_gravity,
            red_humanoid_joint_positions,
            red_humanoid_joint_velocities,
            red_humanoid_foot_contact,
            red_humanoid_foot_forces,
            red_humanoid_raycast_obs,
            time_remaining,
            # red_center_relative_position,
            red_hand_contact,
        ])
        blue_humanoid_obs = jp.concatenate([
            blue_humanoid_linvel,
            blue_humanoid_angvel,
            blue_humanoid_gravity,
            blue_humanoid_joint_positions,
            blue_humanoid_joint_velocities,
            blue_humanoid_foot_contact,
            blue_humanoid_foot_forces,
            blue_humanoid_raycast_obs,
            time_remaining,
            # blue_center_relative_position,
            blue_hand_contact,
        ])

        return red_humanoid_obs, blue_humanoid_obs

    def preprocess_actions(self, actions: jax.Array) -> jax.Array:
        return jp.tanh(actions)
