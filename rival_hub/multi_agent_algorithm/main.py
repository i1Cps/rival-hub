from typing import Callable, Sequence
from functools import partial

import jax
import time

from .custom_types import AgentTransition, IterationState, MultiAgentTransition
from .logger import TrainingLogger, log_training_time
from .loss import ppo_loss_fn
from .network import ActorNetwork, CriticNetwork
from .policy import choose_actions, create_train_states, update, get_gae, get_values_and_next_values
from .normalise import update_running_mean_std
from .wrapper import MultiAgentWrapper


def train(
    environment,
    rng: int,
    log_metrics : Callable[[dict[str, float | int]], None] | None = None,
    *,
    save_checkpoint      : Callable | None = None,
    num_iterations       : int =  1000,
    num_envs             : int = 4096,
    rollout_length       : int = 20,
    num_minibatches      : int = 32,
    num_epochs           : int = 8,
    actor_learning_rate  : float = 0.0003,
    critic_learning_rate : float = 0.0003,
    max_grad_norm        : float | None = None,
    discount             : float = 0.99,
    entropy_cost         : float = 0.005,
    gae_lambda           : float = 0.95,
    clipping_epsilon     : float = 0.2,
    episode_length       : int = 1000,
    actor_layers         : Sequence[int] = [512,256,128],
    critic_layers        : Sequence[int] = [512,256,128],
  ):

    """PPO algorithm for multi agent learning"""

    training_start = time.perf_counter()

    print("lets train!")

    # Wrap the environments for vectorised training, auto resets etc
    env = MultiAgentWrapper(environment, episode_length)

    reset_fn = jax.jit(env.reset)

    # Prepare keys
    master_key = jax.random.PRNGKey(rng)
    master_key, env_key, train_state_key = jax.random.split(master_key, 3)

    # Initialise environments
    env_keys   = jax.random.split(env_key, num_envs)
    env_states = reset_fn(env_keys)

    env_action_dim      = environment.action_size
    env_observation_dim = environment.observation_size

    # Create networks
    actor_network  = ActorNetwork(actor_layers, env_action_dim)
    critic_network = CriticNetwork(critic_layers)

    # Create train state
    actor_train_state, critic_train_state = create_train_states(
        actor_network        = actor_network,
        critic_network       = critic_network,
        actor_input_dims     = env_observation_dim["actor"],
        critic_input_dims    = env_observation_dim["critic"],
        actor_learning_rate  = actor_learning_rate,
        critic_learning_rate = critic_learning_rate,
        max_grad_norm        = max_grad_norm,
        key                  = train_state_key,
    )

    # Pre-load loss function
    loss_fn = partial(
        ppo_loss_fn,
        entropy_cost     = entropy_cost,
        clipping_epsilon = clipping_epsilon,
    )

    def step(carry, _, train_state):
        """Step every parallel environment once"""
        env_states, keys = carry
        next_keys, keys = jax.random.split(keys)

        red_actions, blue_actions = choose_actions(train_state, env_states.obs, keys)
        agent_actions = {
            "red"  : red_actions["actions"],
            "blue" : blue_actions["actions"],
        }
        next_env_states = env.step(env_states, agent_actions)

        red_agent_transition  = AgentTransition(
            log_probs         = red_actions["log_probs"],
            raw_actions       = red_actions["raw_actions"],
            rewards           = next_env_states.reward["red"],
            observations      = env_states.obs["actor"]["red"],
        )

        blue_agent_transition = AgentTransition(
            log_probs         = blue_actions["log_probs"],
            raw_actions       = blue_actions["raw_actions"],
            rewards           = next_env_states.reward["blue"],
            observations      = env_states.obs["actor"]["blue"],
        )

        transition = MultiAgentTransition(
            agents = {
                "red"  : red_agent_transition,
                "blue" : blue_agent_transition,
            },
            dones                    = next_env_states.done,
            truncations              = next_env_states.info["truncation"],
            critic_observations      = env_states.obs["critic"],
            next_critic_observations = next_env_states.obs["critic"],
        )
        return (next_env_states, next_keys), (transition, next_env_states.metrics)

    def rollout(env_states, actor_train_state, keys):
        """Generate a rollout of transitions"""

        step_fn = partial(step, train_state=actor_train_state)
        (next_env_states, _), (stacked_transitions, rollout_metrics) = jax.lax.scan(
            f      = step_fn,
            xs     = None,
            init   = (env_states, keys),
            length = rollout_length
        )
        return stacked_transitions, next_env_states, rollout_metrics

    def update_normaliser(actor_train_state, critic_train_state, transitions):
        new_red_actor_normaliser_params = update_running_mean_std(
            actor_train_state.normaliser_params["red"],
            transitions.agents["red"].observations
        )
        new_blue_actor_normaliser_params = update_running_mean_std(
            actor_train_state.normaliser_params["blue"],
            transitions.agents["blue"].observations
        )
        new_critic_normaliser_params = update_running_mean_std(
            critic_train_state.normaliser_params,
            transitions.critic_observations
        )

        actor_train_state = actor_train_state.replace(
            normaliser_params = {
                "red"  : new_red_actor_normaliser_params,
                "blue" : new_blue_actor_normaliser_params
            }
        )
        critic_train_state = critic_train_state.replace(
            normaliser_params = new_critic_normaliser_params
        )
        return actor_train_state, critic_train_state

    @jax.jit
    def training_iteration(iteration_state: IterationState):

        next_key, learn_key, rollout_key = jax.random.split(iteration_state.key, 3)

        # Call rollout function which will step the environment and collect trajectories
        transitions, next_env_states, rollout_metrics = rollout(
            iteration_state.env_states,
            iteration_state.actor_train_state,
            rollout_key
        )

        # Calculate critic values here, so they act as a baseline for GAE
        baseline_values, baseline_next_values = get_values_and_next_values(
            train_state              = iteration_state.critic_train_state,
            critic_observations      = transitions.critic_observations,
            next_critic_observations = transitions.next_critic_observations,
        )

        # Calculate advantages and returns
        advantages, returns = get_gae(
            transitions = transitions,
            values      = baseline_values,
            next_values = baseline_next_values,
            gae_lambda  = gae_lambda,
            discount    = discount
        )

        # NOTE: could split advantages and store them in AgentTransition struct instead
        transitions = transitions.replace(
            advantages = advantages,
            returns    = returns,
        )

        # Proximal policy optimisation
        actor_train_state, critic_train_state, _ = update(
            actor_train_state  = iteration_state.actor_train_state,
            critic_train_state = iteration_state.critic_train_state,
            num_minibatches    = num_minibatches,
            transitions        = transitions,
            num_epochs         = num_epochs,
            loss_fn            = loss_fn,
            key                = learn_key
        )

        # Update observation normalisers
        actor_train_state, critic_train_state = update_normaliser(actor_train_state, critic_train_state, transitions)

        next_state = IterationState(
            env_states         = next_env_states,
            actor_train_state  = actor_train_state,
            critic_train_state = critic_train_state,
            key                = next_key,
        )
        return next_state, rollout_metrics, transitions

    iteration_state = IterationState(
        env_states         = env_states,
        actor_train_state  = actor_train_state,
        critic_train_state = critic_train_state,
        key                = master_key
    )
    logger = TrainingLogger(
        num_iterations,
        num_envs,
        env_states.metrics,
        log_metrics,
    )
    jax.block_until_ready(iteration_state)

    # Main loop
    for iteration in range(1, num_iterations + 1):
        iteration_start = time.perf_counter()

        iteration_state, metrics, transitions = training_iteration(iteration_state)

        logger.log_rollout(
            iteration       = iteration,
            transitions     = transitions,
            rollout_metrics = metrics,
            iteration_start = iteration_start,
            train_states    = (iteration_state.actor_train_state, iteration_state.critic_train_state),
        )

        if save_checkpoint is not None:
            save_checkpoint(iteration, iteration_state.actor_train_state)

    log_training_time(training_start)
    return iteration_state.actor_train_state, iteration_state.critic_train_state
