import jax
from mujoco_playground._src import mjx_env
from jax import numpy as jp

class MultiAgentWrapper:
    """Vectorise environments and handle auto reset logic"""

    def __init__(self, env: mjx_env.MjxEnv, episode_length: int):
        self.episode_length = episode_length
        self._reset_env     = jax.vmap(env.reset)
        self._step_env      = jax.vmap(env.step)

    def reset(self, key: jax.Array) -> mjx_env.State:
        # Call the environment specific reset function in env.py
        state = self._reset_env(key)
        state.info["reset_key"]  = key
        state.info["steps"]      = jp.zeros_like(state.done, dtype=jp.int32)
        state.info["truncation"] = jp.zeros_like(state.done)
        return state

    def step(self, state: mjx_env.State, actions: dict) -> mjx_env.State:
        # On done, reset step count and done flag
        steps = jp.where(state.done, 0, state.info["steps"])
        state = state.replace(
            done=jp.zeros_like(state.done),
            info={**state.info, "steps": steps},
        )

        # Call the environment specific step function in env.py
        state = self._step_env(state, actions)

        steps += 1
        #NOTE:  Gonna play with this truncation logic in the future
        truncation = jp.logical_and(steps >= self.episode_length, state.done == 0)
        done       = jp.logical_or(state.done, truncation)

        next_keys, keys = jax.vmap(jax.random.split, out_axes=1)(state.info["reset_key"])
        reset_state = self.reset(keys)

        # NOTE: Remember all the data is vectorised so we have to handle resets in a rather perculiar way
        critic_obs     = jp.where(done[:, None], reset_state.obs["critic"], state.obs["critic"])
        red_actor_obs  = jp.where(done[:, None], reset_state.obs["actor"]["red"], state.obs["actor"]["red"])
        blue_actor_obs = jp.where(done[:, None], reset_state.obs["actor"]["blue"], state.obs["actor"]["blue"])
        next_obs = {
            "actor": {
                "red"  : red_actor_obs,
                "blue" : blue_actor_obs,
            },
            "critic": critic_obs
        }

        # NOTE: Following Brax's wrapper logic here.
        def apply_reset_mask(array_after_reset, array_after_step):
            # I think some leafs in mj.data dont have 1 to 1 dims, or something like that
            if array_after_step.shape[:1] != done.shape:
                return array_after_step
            reset_mask = done.reshape(done.shape + (1,) * (array_after_step.ndim - 1))
            return jp.where(reset_mask, array_after_reset, array_after_step)

        # Reset environment state and keep the bookkeeping for the step just taken.
        next_info = jax.tree.map(apply_reset_mask, reset_state.info, state.info)
        next_info.update(
            steps      = steps,
            reset_key  = next_keys,
            truncation = truncation.astype(state.done.dtype),
        )

        # NOTE: I think resetting every environment every step and taking when a done is found is slow and inefficent,
        # we'll improve this later

        next_state = state.replace(
            data = jax.tree.map(apply_reset_mask, reset_state.data, state.data),
            obs  = next_obs,
            done = done.astype(state.done.dtype),
            info = next_info,
        )
        return next_state
