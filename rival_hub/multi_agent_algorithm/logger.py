from collections import deque
from datetime import timedelta
import time

import jax
from jax import numpy as jp
import numpy as np
from .custom_types import EpisodeTotals


def _track_step(running_totals, step_data):
    rewards, dones, step_metrics = step_data

    totals        = running_totals.rewards + rewards
    lengths       = running_totals.lengths + 1
    metric_totals = jax.tree.map(
        lambda running, current: running + current,
        running_totals.metrics,
        step_metrics,
    )

    reset_mask  = jp.expand_dims(dones, axis = -1)
    next_totals = EpisodeTotals(
        rewards = jp.where(reset_mask, 0.0, totals),
        lengths = jp.where(dones, 0, lengths),
        metrics = jax.tree.map(lambda total: jp.where(dones, 0, total), metric_totals),
    )
    return next_totals, (totals, lengths, metric_totals)


class TrainingLogger:

    def __init__(self, num_iterations, num_envs, metrics, log_metrics = None):
        self.num_iterations = num_iterations
        self.log_metrics    = log_metrics
        self.total_steps    = 0

        self.episode_totals = EpisodeTotals(
            rewards = jp.zeros((num_envs, 2)),
            lengths = jp.zeros(num_envs, dtype = jp.int32),
            metrics = jax.tree.map(jp.zeros_like, metrics),
        )
        self.recent_episodes = deque(maxlen = 100)
        self.metric_names    = [
            jax.tree_util.keystr(path, simple = True, separator = " / ")
            for path, _ in jax.tree.flatten_with_path(metrics)[0]
        ]
        self.red_mean_reward      = None
        self.blue_mean_reward     = None
        self.mean_episode_length  = None
        self.mean_episode_metrics = dict.fromkeys(self.metric_names)

    def log_rollout(self, iteration, transitions, rollout_metrics, iteration_start, train_states):
        step_rewards = jp.stack([
            transitions.agents["red"].rewards,
            transitions.agents["blue"].rewards,
        ], axis = -1)

        self.episode_totals, step_totals = jax.lax.scan(
            f    = _track_step,
            xs   = (step_rewards, transitions.dones, rollout_metrics),
            init = self.episode_totals,
        )
        totals, lengths, metric_totals, dones = jax.device_get((*step_totals, transitions.dones))
        finished = dones.astype(bool)

        if finished.any():
            completed_metrics  = [values[finished] for values in jax.tree.leaves(metric_totals)]
            completed_episodes = np.column_stack((totals[finished], lengths[finished], *completed_metrics))
            self.recent_episodes.extend(completed_episodes)
            red_reward, blue_reward, mean_length, *metric_means = np.mean(self.recent_episodes, axis = 0)
            self.red_mean_reward      = red_reward
            self.blue_mean_reward     = blue_reward
            self.mean_episode_length  = mean_length
            self.mean_episode_metrics = dict(zip(self.metric_names, metric_means, strict = True))

        # Wait for asynchronous training work before stopping the timer.
        jax.block_until_ready(train_states)
        iteration_seconds = time.perf_counter() - iteration_start
        steps_per_second  = dones.size / iteration_seconds
        self.total_steps  += dones.size

        log_iteration(
            iteration            = iteration,
            num_iterations       = self.num_iterations,
            red_mean_reward      = self.red_mean_reward,
            blue_mean_reward     = self.blue_mean_reward,
            mean_episode_length  = self.mean_episode_length,
            mean_episode_metrics = self.mean_episode_metrics,
            iteration_seconds    = iteration_seconds,
            steps_per_second     = steps_per_second,
            total_steps          = self.total_steps,
        )

        if self.log_metrics is not None:
            episode_means = {
                **self.mean_episode_metrics,
                "red_reward": self.red_mean_reward,
                "blue_reward": self.blue_mean_reward,
                "length": self.mean_episode_length,
            }
            self.log_metrics({
                **{
                    f"episode/{name.replace(' / ', '/')}": float(value)
                    for name, value in episode_means.items()
                    if value is not None
                },
                "iteration": iteration,
                "total_steps": self.total_steps,
                "sps": steps_per_second,
                "iteration_seconds": iteration_seconds,
            })


def log_training_time(training_start):
    training_seconds = time.perf_counter() - training_start
    print(f"Training time {timedelta(seconds=round(training_seconds))}", flush=True)


# Console log formatting
def log_iteration(
    iteration            : int,
    num_iterations       : int,
    *,
    red_mean_reward      : float | None,
    blue_mean_reward     : float | None,
    mean_episode_length  : float | None,
    iteration_seconds    : float,
    steps_per_second     : float,
    total_steps          : int,
    mean_episode_metrics : dict,
) -> None:
    """ Log metrics """

    line_width     = 80
    label_width    = line_width // 2
    heading        = f"Learning iteration {iteration}/{num_iterations}"
    red_reward     = f"\033[31m{red_mean_reward:.4f}\033[0m" if red_mean_reward is not None else "—"
    blue_reward    = f"\033[34m{blue_mean_reward:.4f}\033[0m" if blue_mean_reward is not None else "—"
    episode_length = f"{mean_episode_length:.2f}" if mean_episode_length is not None else "—"

    rows = [
        ("Red mean episode reward:", red_reward),
        ("Blue mean episode reward:", blue_reward),
    ]
    rows.extend(
        (f"{name.replace('_', ' ').capitalize()}:", f"{value:.4f}" if value is not None else "—")
        for name, value in mean_episode_metrics.items()
    )
    rows.extend((
        ("Mean episode length:", episode_length),
        ("Total steps:", str(total_steps)),
        ("SPS:", f"{steps_per_second:,.0f}"),
        ("Iteration time:", f"{iteration_seconds:.3f}s"),
    ))
    lines = ["#" * line_width, heading.center(line_width), ""]
    lines.extend(f"{label:>{label_width}} {value}" for label, value in rows)
    print("\n".join(lines) + "\n", flush=True)
