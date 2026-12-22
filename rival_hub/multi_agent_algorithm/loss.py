import jax
from jax import numpy as jp

from rival_hub.multi_agent_algorithm.custom_types import CustomTrainState, MultiAgentTransition
from .normalise import normalise_obs
import distrax

def actor_loss_fn(
    train_state: CustomTrainState,
    weights,
    raw_obs,
    raw_actions,
    log_action_stds,
    old_log_probs,
    normaliser_params,
    advantages,
    entropy_cost,
    clipping_epsilon,
    key,
):

    # Calculate the actor loss using advantages and action probabilities
    normalised_observations = normalise_obs(raw_obs, normaliser_params)

    # Sample a distribution using the current policy
    action_means    = train_state.apply_fn(weights, normalised_observations)
    dist            = distrax.MultivariateNormalDiag(action_means, jp.exp(log_action_stds))

    # We need the new probabilities of these raw actions under the new dist
    raw_log_probs = dist.log_prob(raw_actions)
    log_det       = distrax.Tanh().forward_log_det_jacobian(raw_actions)
    new_log_probs = raw_log_probs - log_det.sum(-1)

    log_prob_ratio = new_log_probs - old_log_probs
    prob_ratio = jp.exp(log_prob_ratio)

    actor_loss1 = advantages * prob_ratio
    actor_loss2 = advantages * jp.clip(prob_ratio, 1-clipping_epsilon, 1+clipping_epsilon)
    actor_loss  = -jp.mean(jp.minimum(actor_loss1, actor_loss2))

    # Handle entropy bonus
    sample          = dist.sample(seed=key)
    raw_entropy     = dist.entropy()
    entropy_log_det = distrax.Tanh().forward_log_det_jacobian(sample)
    entropy         = jp.mean(raw_entropy + entropy_log_det.sum(-1))
    entropy_loss    = entropy_cost * -entropy

    # Estimate KL from the rollout policy to the current policy, using live samples
    approx_kl = jp.expm1(log_prob_ratio) - log_prob_ratio
    return actor_loss, entropy_loss, approx_kl

def ppo_loss_fn(
    actor_params,
    critic_params,
    trajectories       : MultiAgentTransition,
    actor_train_state  : CustomTrainState,
    critic_train_state : CustomTrainState,
    clipping_epsilon   : float,
    entropy_cost       : float,
    key,
):

    red_key, blue_key = jax.random.split(key)

    # Swap (envs_per_minibatch, time, ...) back to (time, envs_per_minibatch, ...).
    trajectories = jax.tree_util.tree_map(lambda x: jp.swapaxes(x,0,1), trajectories)

    # normalise advantages or else small rewards don't blah blah blah
    advantages = (trajectories.advantages - trajectories.advantages.mean()) / (trajectories.advantages.std() + 1e-8)

    red_policy_loss, red_entropy_loss, red_approx_kl = actor_loss_fn(
        train_state       = actor_train_state,
        weights           = actor_params["red_params"]["weights"],
        raw_obs           = trajectories.agents["red"].observations,
        raw_actions       = trajectories.agents["red"].raw_actions,
        old_log_probs     = trajectories.agents["red"].log_probs,
        normaliser_params = actor_train_state.normaliser_params["red"],
        log_action_stds   = actor_params["red_params"]["log_action_stds"],
        advantages        = advantages[...,0],
        key               = red_key,
        entropy_cost      = entropy_cost,
        clipping_epsilon  = clipping_epsilon,
    )

    blue_policy_loss, blue_entropy_loss, blue_approx_kl = actor_loss_fn(
        train_state       = actor_train_state,
        weights           = actor_params["blue_params"]["weights"],
        raw_obs           = trajectories.agents["blue"].observations,
        raw_actions       = trajectories.agents["blue"].raw_actions,
        old_log_probs     = trajectories.agents["blue"].log_probs,
        log_action_stds   = actor_params["blue_params"]["log_action_stds"],
        normaliser_params = actor_train_state.normaliser_params["blue"],
        advantages        = advantages[...,1],
        key               = blue_key,
        entropy_cost      = entropy_cost,
        clipping_epsilon  = clipping_epsilon,
    )

    red_actor_loss = red_policy_loss + red_entropy_loss
    blue_actor_loss = blue_policy_loss + blue_entropy_loss

    # Calculate the critic loss, using new values for the critics prediction
    raw_critic_obs        = trajectories.critic_observations
    normalised_critic_obs = normalise_obs(raw_critic_obs, critic_train_state.normaliser_params)

    new_values   = critic_train_state.apply_fn(critic_params, normalised_critic_obs) # [rollout length, minibatch, 2]
    critic_error = trajectories.returns - new_values
    critic_loss  = jp.mean(critic_error * critic_error) * 0.5 * 0.5

    return critic_loss + red_actor_loss + blue_actor_loss
