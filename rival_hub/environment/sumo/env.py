from mujoco_playground._src import mjx_env
from mujoco_playground import locomotion
from jax import numpy as jp
import jax
import mujoco
from mujoco import mjx
from ml_collections import config_dict


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        iterations    = 15,
        ls_iterations = 40,
        naconmax      = 100000,
        njmax         = 200,
        seed          = 0,
    )


def sample_positions_in_circle(key, radius = 2, too_close = 0.5):
    def sample(args):
        key, _, _ = args
        key, radius_key, theta_key = jax.random.split(key, 3)
        sampled_radius = jax.random.uniform(radius_key, (2,), minval=0, maxval=radius)
        sampled_theta  = jax.random.uniform(theta_key, (2,), minval=-jp.pi, maxval=jp.pi)
        return key, sampled_radius, sampled_theta

    def collision(args):
        _, sampled_radius, sampled_theta = args
        x = sampled_radius * jp.cos(sampled_theta)
        y = sampled_radius * jp.sin(sampled_theta)
        distance = jp.sqrt((x[1] - x[0]) ** 2 + (y[1] - y[0]) ** 2)
        return distance < too_close

    first_sample = sample((key, jp.zeros(2), jp.zeros(2)))
    return jax.lax.while_loop(collision, sample, first_sample)


class Sumo(mjx_env.MjxEnv):
    """ Environment to train two humanoids to play sumo"""

    def __init__(
        self,
        config: config_dict.ConfigDict,
        config_overrides = None
    ):

        super().__init__(config, config_overrides)
        self._xml_path  = "rival_hub/environment/sumo/model.xml"
        self._mj_model  = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self.sim_dt
        self._mj_model.opt.iterations = self._config.iterations
        self._mj_model.opt.ls_iterations = self._config.ls_iterations
        self._mjx_model = mjx_env.put_model(self._mj_model, impl=self._config.impl)

        # Environment constants
        arena = self._mj_model.geom("sumo_arena")
        self._arena_height = arena.pos[2] + arena.size[1]
        self._ray_max_distance         = 5.0
        self._ray_distance_scale       = 3.0
        self._standing_height          = 1.0
        self._standing_reward          = 2.0

        self._win_reward_weight        = 2000.0
        self._lose_cost_weight         = -1000.0
        self._draw_cost_weight         = -1000.0

        self._episode_length           = self._config.episode_length
        self._min_height               = 0.5
        self._min_upright_alignment    = jp.cos(jp.deg2rad(70.0))
        self._blue_humanoid_site_index = self._mj_model.site("blue_humanoid").id
        self._red_humanoid_site_index  = self._mj_model.site("red_humanoid").id

        self._start_pose               = jp.array(self._mj_model.keyframe("home").qpos)
        self._radius = 2
        self._spawn_radius = self._radius - 0.5


        red_humanoid_joint_names = []
        blue_humanoid_joint_names = []
        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if "red" in joint_name and "root" not in joint_name:
                red_humanoid_joint_names.append(joint_name)
            if "blue" in joint_name and "root" not in joint_name:
                blue_humanoid_joint_names.append(joint_name)

        self._red_humanoid_joint_position_ids  = mjx_env.get_qpos_ids(self._mj_model, red_humanoid_joint_names)
        self._red_humanoid_joint_velocity_ids  = mjx_env.get_qvel_ids(self._mj_model, red_humanoid_joint_names)
        self._blue_humanoid_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, blue_humanoid_joint_names)
        self._blue_humanoid_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, blue_humanoid_joint_names)
        self._red_humanoid_root_position_ids   = mjx_env.get_qpos_ids(self._mj_model, ["red_humanoid_root"])[:3]
        self._blue_humanoid_root_position_ids  = mjx_env.get_qpos_ids(self._mj_model, ["blue_humanoid_root"])[:3]

        # NOTE: this loop is uglyish
        red_humanoid_raycast_ids        = []
        red_humanoid_contact_force_ids  = []
        blue_humanoid_raycast_ids       = []
        blue_humanoid_contact_force_ids = []

        for sensor_id in range(self._mj_model.nsensor):
            sensor_name = self._mj_model.sensor(sensor_id).name
            sensor_type = self._mj_model.sensor_type[sensor_id]
            adr = self._mj_model.sensor_adr[sensor_id]
            dim = self._mj_model.sensor_dim[sensor_id]
            data_indices = range(adr, adr + dim)

            is_rangefinder = sensor_type == mujoco.mjtSensor.mjSENS_RANGEFINDER

            if "ray" in sensor_name and is_rangefinder:
                if "red" in sensor_name:
                    red_humanoid_raycast_ids.extend(data_indices)

                if "blue" in sensor_name:
                    blue_humanoid_raycast_ids.extend(data_indices)

            is_contact_force = (
                sensor_type == mujoco.mjtSensor.mjSENS_CONTACT
                and sensor_name.endswith("_contact_force")
            )
            if is_contact_force:
                if dim != 3:
                    raise ValueError(
                        f"Expected a 3D contact force from {sensor_name}, got {dim}."
                    )

                if "red" in sensor_name:
                    red_humanoid_contact_force_ids.extend(data_indices)

                if "blue" in sensor_name:
                    blue_humanoid_contact_force_ids.extend(data_indices)

        self._red_humanoid_raycast_ids        = jp.array(red_humanoid_raycast_ids)
        self._red_humanoid_contact_force_ids  = jp.array(red_humanoid_contact_force_ids)
        self._blue_humanoid_raycast_ids       = jp.array(blue_humanoid_raycast_ids)
        self._blue_humanoid_contact_force_ids = jp.array(blue_humanoid_contact_force_ids)

    # Resets the environment to an initial state
    def reset(self, rng: jax.Array) -> mjx_env.State:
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
        qvel = jp.zeros((self._mj_model.nv,))

        data = mjx_env.make_data(
            self.mj_model,
            qpos     = qpos,
            qvel     = qvel,
            impl     = self.mjx_model.impl.value,
            njmax    = self._config.njmax,
            naconmax = self._config.naconmax,
        )
        data = mjx.forward(self.mjx_model, data)

        done, zero = jp.zeros(2)
        reward  = {"red": zero, "blue": zero}
        info    = {
            "rng"  : rng,
            "steps": jp.array(0.0),
            "agent_terminated": {"red": jp.array(False),"blue": jp.array(False),},
            "draw"   : jp.array(False),
        }
        obs = self._calculate_obs(data, info["steps"])
        metrics = {
            "red_alive_reward"   : zero,
            "blue_alive_reward"  : zero,
            "red_win_reward"     : zero,
            "blue_win_reward"    : zero,
            "red_win_rate"       : zero,
            "blue_win_rate"      : zero,
            "red_lose_cost"      : zero,
            "blue_lose_cost"     : zero,
            "red_draw_cost"      : zero,
            "blue_draw_cost"     : zero,
        }

        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, actions: dict[str, jax.Array]) -> mjx_env.State:
        red_humanoid_actions  = actions["red"]
        blue_humanoid_actions = actions["blue"]
        ctrl  = jp.concatenate([red_humanoid_actions, blue_humanoid_actions], axis = -1)
        data  = mjx_env.step(self.mjx_model, state.data, ctrl, self.n_substeps)
        steps = state.info["steps"] + 1

        terminated  = self._calculate_agent_terminations(data)
        either_fell = jp.logical_or(terminated["red"], terminated["blue"])
        draw        = jp.logical_and(steps >= self._episode_length, jp.logical_not(either_fell))

        total_rewards, reward_metrics = self._calculate_reward(data, terminated, draw)
        termination = jp.where(jp.logical_or(either_fell, draw), 1.0, 0.0)
        obs         = self._calculate_obs(data, steps)

        info = {
            **state.info,
            "agent_terminated": terminated,
            "draw": draw
        }
        return mjx_env.State(data, obs, total_rewards, termination, reward_metrics, info)

    def _calculate_agent_terminations(self, data: mjx.Data) -> dict[str, jax.Array]:
        red_torso_height = data.site_xpos[self._red_humanoid_site_index][2] - self._arena_height
        red_torso_up     = data.site_xmat[self._red_humanoid_site_index][2, 2]
        red_torso_fallen = jp.logical_or(red_torso_height < self._min_height, red_torso_up < self._min_upright_alignment)

        red_body_contacts       = mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_arena_contact")[0]
        red_left_foot_contacts  = mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_left_foot_floor_contact")[0]
        red_right_foot_contacts = mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_right_foot_floor_contact")[0]
        red_non_foot_contact    = red_body_contacts > red_left_foot_contacts + red_right_foot_contacts

        blue_torso_height = data.site_xpos[self._blue_humanoid_site_index][2] - self._arena_height
        blue_torso_up     = data.site_xmat[self._blue_humanoid_site_index][2, 2]
        blue_torso_fallen = jp.logical_or(blue_torso_height < self._min_height, blue_torso_up < self._min_upright_alignment)

        blue_body_contacts       = mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_arena_contact")[0]
        blue_left_foot_contacts  = mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_left_foot_floor_contact")[0]
        blue_right_foot_contacts = mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_right_foot_floor_contact")[0]
        blue_non_foot_contact    = blue_body_contacts > blue_left_foot_contacts + blue_right_foot_contacts

        return {
            "red"  : jp.logical_or(red_torso_fallen, red_non_foot_contact),
            "blue" : jp.logical_or(blue_torso_fallen, blue_non_foot_contact),
        }

    def _calculate_reward(
        self,
        data: mjx.Data,
        agent_terminated: dict,
        draw: jax.Array,
    ) -> tuple:
        # Prefer standing tall without terminating ordinary crouching (from openAI paper)
        red_alive_reward = jp.where(
            data.site_xpos[self._red_humanoid_site_index][2] - self._arena_height >= self._standing_height,
            self._standing_reward,
            -self._standing_reward,
        ) * self.dt
        blue_alive_reward = jp.where(
            data.site_xpos[self._blue_humanoid_site_index][2] - self._arena_height >= self._standing_height,
            self._standing_reward,
            -self._standing_reward,
        ) * self.dt

        # A win requires the opponent to fall while this agent stays up
        red_fell        = agent_terminated["red"]
        blue_fell       = agent_terminated["blue"]
        red_won         = jp.logical_and(blue_fell, jp.logical_not(red_fell))
        blue_won        = jp.logical_and(red_fell, jp.logical_not(blue_fell))
        red_win_reward  = jp.where(red_won,   self._win_reward_weight, 0.0)
        blue_win_reward = jp.where(blue_won,  self._win_reward_weight, 0.0)
        red_lose_cost   = jp.where(red_fell,  self._lose_cost_weight, 0.0)
        blue_lose_cost  = jp.where(blue_fell, self._lose_cost_weight, 0.0)
        draw_cost       = jp.where(draw, self._draw_cost_weight, 0.0)

        total_red_rewards   = red_alive_reward + red_win_reward + red_lose_cost + draw_cost
        total_blue_rewards  = blue_alive_reward + blue_win_reward + blue_lose_cost + draw_cost
        total_rewards = {
            "red": total_red_rewards,
            "blue": total_blue_rewards,
        }
        reward_metrics = {
            "red_alive_reward"   : red_alive_reward,
            "blue_alive_reward"  : blue_alive_reward,
            "red_win_reward"     : red_win_reward,
            "blue_win_reward"    : blue_win_reward,
            "red_win_rate"       : jp.where(red_won, 1.0, 0.0),
            "blue_win_rate"      : jp.where(blue_won, 1.0, 0.0),
            "red_lose_cost"      : red_lose_cost,
            "blue_lose_cost"     : blue_lose_cost,
            "red_draw_cost"      : draw_cost,
            "blue_draw_cost"     : draw_cost,
        }
        return total_rewards, reward_metrics

    def _calculate_obs(self, data: mjx.Data, steps: jax.Array) -> mjx_env.Observation:

        # Get the local base linear velocity of both humanoids
        red_humanoid_linvel  = mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_local_linear_velocity")
        blue_humanoid_linvel = mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_local_linear_velocity")

        # Get the local base angular velocity of both humanoids
        red_humanoid_angvel  = mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_local_angular_velocity")
        blue_humanoid_angvel = mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_local_angular_velocity")

        # projected_gravity for each humanoid
        red_humanoid_gravity  = -mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_world_up_local")
        blue_humanoid_gravity = -mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_world_up_local")

        # Joint angles for both humanoids.
        red_humanoid_joint_positions  = data.qpos[self._red_humanoid_joint_position_ids]
        blue_humanoid_joint_positions = data.qpos[self._blue_humanoid_joint_position_ids]

        # Joint velocities for both humanoid
        red_humanoid_joint_velocities  = data.qvel[self._red_humanoid_joint_velocity_ids]
        blue_humanoid_joint_velocities = data.qvel[self._blue_humanoid_joint_velocity_ids]

        red_xy  = data.qpos[self._red_humanoid_root_position_ids[:2]]
        blue_xy = data.qpos[self._blue_humanoid_root_position_ids[:2]]

        red_humanoid_ring_edge_distance = jp.atleast_1d(
            1.0 - jp.linalg.norm(red_xy) / self._radius
        )
        blue_humanoid_ring_edge_distance = jp.atleast_1d(
            1.0 - jp.linalg.norm(blue_xy) / self._radius
        )

        red_humanoid_to_opponent = mjx_env.get_sensor_data(
            self._mj_model, data, "red_humanoid_opponent_relative_position"
        )[:2] / self._radius
        blue_humanoid_to_opponent = mjx_env.get_sensor_data(
            self._mj_model, data, "blue_humanoid_opponent_relative_position"
        )[:2] / self._radius

        # Foot contact and force observations
        blue_humanoid_foot_contact = jp.array([
            mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_left_foot_floor_contact")[0] > 0,
            mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_right_foot_floor_contact")[0] > 0,
        ])

        red_humanoid_foot_contact = jp.array([
            mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_left_foot_floor_contact")[0] > 0,
            mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_right_foot_floor_contact")[0] > 0,
        ])


        red_humanoid_foot_forces = jp.concatenate([
            mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_left_foot_contact_force"),
            mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_right_foot_contact_force"),
        ])

        blue_humanoid_foot_forces = jp.concatenate([
            mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_left_foot_contact_force"),
            mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_right_foot_contact_force"),
        ])

        red_humanoid_raycast_distances = data.sensordata[
            self._red_humanoid_raycast_ids
        ]
        blue_humanoid_raycast_distances = data.sensordata[
            self._blue_humanoid_raycast_ids
        ]
        red_humanoid_raycast_obs = jp.where(
            (red_humanoid_raycast_distances >= 0.0) & (red_humanoid_raycast_distances <= self._ray_max_distance),
            jp.tanh(red_humanoid_raycast_distances / self._ray_distance_scale),
            1.0,
        )
        blue_humanoid_raycast_obs = jp.where(
            (blue_humanoid_raycast_distances >= 0.0) & (blue_humanoid_raycast_distances <= self._ray_max_distance),
            jp.tanh(blue_humanoid_raycast_distances / self._ray_distance_scale),
            1.0,
        )

        # Match clock
        time_remaining = jp.atleast_1d(jp.clip(
            1.0 - steps / self._episode_length, 0.0, 1.0
        ))

        red_hand_contact = jp.array([
            mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_left_hand_opponent_contact")[0] > 0,
            mjx_env.get_sensor_data(self._mj_model, data, "red_humanoid_right_hand_opponent_contact")[0] > 0,
        ])
        blue_hand_contact = jp.array([
            mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_left_hand_opponent_contact")[0] > 0,
            mjx_env.get_sensor_data(self._mj_model, data, "blue_humanoid_right_hand_opponent_contact")[0] > 0,
        ])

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
            blue_hand_contact,
        ])

        global_qpos = data.qpos
        global_qvel = data.qvel
        contact_forces = jp.concatenate([
            data.sensordata[self._red_humanoid_contact_force_ids],
            data.sensordata[self._blue_humanoid_contact_force_ids],
        ])
        global_critic_obs = jp.concatenate([
            red_humanoid_obs,
            blue_humanoid_obs,
            global_qpos,
            global_qvel,
            red_humanoid_to_opponent,
            blue_humanoid_to_opponent,
            red_humanoid_ring_edge_distance,
            blue_humanoid_ring_edge_distance,
            contact_forces,
        ])

        return {
            "actor": {
                "red": red_humanoid_obs,
                "blue": blue_humanoid_obs,
            },
            "critic" : global_critic_obs,
        }

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return self._mj_model.nu // 2

    @property
    def observation_size(self) -> dict[str, int]:
        return {
            "actor"  : 126,
            "critic" : 470,
        }

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

locomotion.register_environment('sumo', Sumo, default_config)
