import argparse
import os
import time
from math import atan2, degrees, hypot

import jax
import mujoco
import mujoco.viewer
import warp as wp

from .registry import PLAY_ENV_REGISTRY

def play(args) -> None:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    wp.config.log_level = wp.LOG_WARNING

    env_name = args.env
    rng = jax.random.PRNGKey(args.seed)

    # Instantiate the play environment
    play_env = PLAY_ENV_REGISTRY[env_name]()

    model = play_env.mj_model
    data = mujoco.MjData(model)

    # Reset the environment
    data, rng = play_env.reset(data, rng)
    mujoco.mj_forward(model, data)

    paused = False

    def key_callback(keycode):
        nonlocal paused, rng, data

        if keycode == ord(" "):
            paused = not paused

        elif keycode == ord("R"):
            data, rng = play_env.reset(data, rng)
            mujoco.mj_forward(model, data)
            viewer.sync()

        # Delegate to environment-specific key handler
        elif hasattr(play_env, "key_callback"):
            play_env.key_callback(keycode)


    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.sync()

        # Enable fog rendering
        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1

        with viewer.lock():
            if env_name == "sumo":
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = True
                platform = model.geom("sumo_arena")
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = data.geom_xpos[platform.id]
                viewer.cam.lookat[2] += platform.size[1]
                viewer.cam.distance = 10.0
                viewer.cam.azimuth = 90.0
                viewer.cam.elevation = -37.0
            else:
                camera_id = model.camera("default").id
                body_id = model.cam_bodyid[camera_id]
                if body_id != 0:
                    lookat = data.subtree_com[body_id]
                    x, y, z = data.cam_xpos[camera_id] - lookat
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    viewer.cam.trackbodyid = body_id
                    viewer.cam.lookat[:] = lookat
                    viewer.cam.distance = hypot(x, y, z)
                    viewer.cam.azimuth = degrees(atan2(-y, -x))
                    viewer.cam.elevation = degrees(atan2(-z, hypot(x, y)))
                else:
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = camera_id

        viewer.sync()

        while viewer.is_running():
            if env_name == "sumo":
                remaining_steps = play_env.episode_length - play_env.episode_steps
                seconds = remaining_steps * play_env.ctrl_dt
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, "Time left", f"{seconds:.2f} s"))
            viewer.sync()
            if not paused:
                t0 = time.perf_counter()
                model, data, rng, done = play_env.step(model, data, rng)
                if done:
                    data, rng = play_env.reset(data, rng)

                mujoco.mj_forward(model, data)
                viewer.sync()

                elapsed = time.perf_counter() - t0
                to_sleep = play_env.ctrl_dt - elapsed
                if to_sleep > 0:
                    time.sleep(to_sleep)


def cli():
    parser = argparse.ArgumentParser(description="Play a trained policy in Mujoco")
    parser.add_argument("--env", choices=sorted(PLAY_ENV_REGISTRY), default="sumo")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    play(args)


if __name__ == "__main__":
    cli()
