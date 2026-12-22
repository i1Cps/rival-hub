from typing import Callable

import jax
import optax
import distrax
from jax import numpy as jp

from rival_hub.multi_agent_algorithm.network import ActorNetwork, CriticNetwork

from .custom_types import CustomTrainState, MultiAgentTransition
from .normalise import init_running_mean_std, normalise_obs

def create_train_states(
    actor_network        : ActorNetwork,
    critic_network       : CriticNetwork,
    actor_input_dims     : int,
    critic_input_dims    : int,
    actor_learning_rate  : float,
    critic_learning_rate : float,
    max_grad_norm        : float | None,
    key                  : jax.Array,
):
    """
    This function will create a critic train state and actor train_states
    """

    actor_key1, actor_key2, critic_key = jax.random.split(key, 3)

    actor_dummy_obs  = jp.zeros((1, actor_input_dims))
    critic_dummy_obs = jp.zeros((1, critic_input_dims))

    actor1_variables  = actor_network.init(actor_key1, actor_dummy_obs)
    actor2_variables  = actor_network.init(actor_key2, actor_dummy_obs)
    critic_variables  = critic_network.init(critic_key, critic_dummy_obs)

    def optimizer(learning_rate):
        adam = optax.adam(learning_rate)
        if max_grad_norm is None: return adam
        return optax.chain(optax.clip_by_global_norm(max_grad_norm), adam)

    actor_optimizer = optimizer(actor_learning_rate)

    actor_train_state = CustomTrainState.create(
        apply_fn = actor_network.apply,
        tx = optax.partition(
            transforms = {
            "red_actor_optimiser"  : actor_optimizer,
            "blue_actor_optimiser" : actor_optimizer
            },
            param_labels = {
            "red_params"  : "red_actor_optimiser",
            "blue_params" : "blue_actor_optimiser"
            }
        ),
        params = {
            "red_params": {
                "weights"         : actor1_variables,
                "log_action_stds" : jp.zeros(actor_network.n_actions)
            },
            "blue_params": {
                "weights"         : actor2_variables,
                "log_action_stds" : jp.zeros(actor_network.n_actions)
            },
        },
        normaliser_params = {
            "red"  : init_running_mean_std(actor_dummy_obs.shape[1:]),
            "blue" : init_running_mean_std(actor_dummy_obs.shape[1:]),
        },
    )

    critic_train_state = CustomTrainState.create(
        apply_fn = critic_network.apply,
        params   = critic_variables,
        tx = optimizer(critic_learning_rate),
        normaliser_params = init_running_mean_std(critic_dummy_obs.shape[1:]),
    )
    return actor_train_state, critic_train_state

# Calculate actions for both Red and Blue agents
def choose_actions(
    train_state: CustomTrainState,
    raw_observations: dict,
    key: jax.Array,
) -> tuple[dict, dict]:

    """ Output actions, raw actions and log probabilities from Actor network """

    # Quick key split
    red_key, blue_key = jax.random.split(key)

    red_observations  = normalise_obs(raw_observations["actor"]["red"], train_state.normaliser_params["red"])
    blue_observations = normalise_obs(raw_observations["actor"]["blue"], train_state.normaliser_params["blue"])

    # Get the action means and stds to create our action distribution
    red_means    = train_state.apply_fn(train_state.params["red_params"]["weights"], red_observations)
    red_log_stds = train_state.params["red_params"]["log_action_stds"]
    red_stds     = jp.exp(red_log_stds)
    red_stds     = jp.broadcast_to(red_stds, red_means.shape)
    red_dist     = distrax.MultivariateNormalDiag(red_means, red_stds)

    blue_means    = train_state.apply_fn(train_state.params["blue_params"]["weights"], blue_observations)
    blue_log_stds = train_state.params["blue_params"]["log_action_stds"]
    blue_stds     = jp.exp(blue_log_stds)
    blue_stds     = jp.broadcast_to(blue_stds, blue_means.shape)
    blue_dist     = distrax.MultivariateNormalDiag(blue_means, blue_stds)

    # Sample action and log probablities
    red_raw_actions, red_raw_log_probs   = red_dist.sample_and_log_prob(seed=red_key)
    blue_raw_actions, blue_raw_log_probs = blue_dist.sample_and_log_prob(seed=blue_key)

    # Sample in tanh space and apply probability density correction
    red_actions, red_log_det = distrax.Tanh().forward_and_log_det(red_raw_actions)
    red_action_log_probs = red_raw_log_probs - red_log_det.sum(-1)

    blue_actions, blue_log_det = distrax.Tanh().forward_and_log_det(blue_raw_actions)
    blue_action_log_probs = blue_raw_log_probs - blue_log_det.sum(-1)

    red_return = {
        "actions"     : red_actions,
        "log_probs"   : red_action_log_probs,
        "raw_actions" : red_raw_actions,
    }

    blue_return = {
        "actions"     : blue_actions,
        "log_probs"   : blue_action_log_probs,
        "raw_actions" : blue_raw_actions,
    }
    return red_return, blue_return

# NOTE: Could combine these two functions below ?!
@jax.jit
def get_values_and_next_values(train_state, critic_observations, next_critic_observations):
    # Join the last observation to calculate the next values array
    last_critic_obs       = next_critic_observations[-1:]
    critic_obs            = jp.concatenate([critic_observations, last_critic_obs], axis = 0)
    normalised_critic_obs = normalise_obs(critic_obs, train_state.normaliser_params)

    # Get values
    values = train_state.apply_fn(train_state.params, normalised_critic_obs)

    next_values = values[1:]
    values      = values[:-1]
    return values, next_values

@jax.jit
def get_gae(
    transitions,
    values,
    next_values,
    gae_lambda,
    discount,
):

    # Stack the rewards to line up with each critic heads output
    red_rewards  = transitions.agents["red"].rewards
    blue_rewards = transitions.agents["blue"].rewards
    rewards      = jp.stack([red_rewards, blue_rewards], axis=-1)

    # At this point termination = done OR trunc
    # We need an termination variable not including the trunc
    truncations  = transitions.truncations
    terminations = jp.logical_and(transitions.dones, jp.logical_not(truncations))

    truncations_mask  = 1 - truncations
    terminations_mask = 1 - terminations # [minibatch]

    truncations_mask  = jp.expand_dims(truncations_mask, axis=-1) # [minebatch, 1]
    terminations_mask = jp.expand_dims(terminations_mask, axis=-1)

    deltas  = rewards + discount * terminations_mask * next_values - values
    deltas *= truncations_mask

    advantages = jp.zeros_like(deltas) # [rollout length, minibatch, 2]

    def compute_advantage(advantage_carry, xs):
        delta, truncations_mask, terminations_mask = xs
        advantage = delta + discount * terminations_mask * gae_lambda * truncations_mask * advantage_carry
        return advantage, advantage

    _, advantages = jax.lax.scan(
        f       = compute_advantage,
        xs      = (deltas, truncations_mask, terminations_mask),
        init    = advantages[0],
        reverse = True
    )

    returns = advantages + values
    return jax.lax.stop_gradient(advantages), jax.lax.stop_gradient(returns)


@ jax.jit(static_argnames=["num_minibatches", "num_epochs", "loss_fn"])
def update(
    actor_train_state  : CustomTrainState,
    critic_train_state : CustomTrainState,
    transitions        : MultiAgentTransition,
    num_minibatches    : int,
    num_epochs         : int,
    loss_fn            : Callable,
    key                : jax.Array,
):
    def epoch_fn(carry, _):

        def minibatch_fn(carry, minibatch):
            actor_train_state, critic_train_state, key = carry
            next_key, key = jax.random.split(key)

            # This function will scan through batches of trajectories and call teh loss fn on each one
            loss, (actor_gradients, critic_gradients) = jax.value_and_grad(loss_fn, argnums=[0,1])(
                actor_train_state.params,
                critic_train_state.params,
                actor_train_state  = actor_train_state,
                critic_train_state = critic_train_state,
                trajectories       = minibatch,
                key                = key,
            )

            # Apply gradients
            updated_actor_train_state = actor_train_state.apply_gradients(grads=actor_gradients)
            update_critic_train_state = critic_train_state.apply_gradients(grads=critic_gradients)
            return (updated_actor_train_state, update_critic_train_state, next_key), loss

        actor_train_state, critic_train_state, key = carry

        # Shuffles and batches trajectories into mini batches
        def shuffle_and_batch_data(x: jp.ndarray):
            # input shape  : [unroll_length, num_envs, ...]
            # output shape : [num_minibatches, num_envs // num_minibatches, unroll_length, ...]
            x = jp.swapaxes(x, 0, 1)
            x = jax.random.permutation(key, x)
            x = jp.reshape(x, (num_minibatches, -1) + x.shape[1:])
            return x

        minibatches = jax.tree.map(shuffle_and_batch_data, transitions)

        (actor_train_state, critic_train_state, next_key), losses = jax.lax.scan(
            f      = minibatch_fn,
            xs     = minibatches,
            init   = (actor_train_state, critic_train_state, key),
            length = num_minibatches
        )
        return (actor_train_state, critic_train_state, next_key), losses

    (actor_train_state, critic_train_state, next_key), total_losses = jax.lax.scan(
        f      = epoch_fn,
        xs     =  None,
        init   = (actor_train_state, critic_train_state, key),
        length = num_epochs
    )
    return actor_train_state, critic_train_state, total_losses, next_key
