from flax.training.train_state import TrainState
from flax import struct
from jax import numpy as jp
from typing import NamedTuple

@struct.dataclass
class AgentTransition:
    observations      : jp.ndarray
    raw_actions       : jp.ndarray
    log_probs         : jp.ndarray
    rewards           : jp.ndarray

# NOTE: wondering if seperating truncations and termination per agent could serve for better learning
@struct.dataclass
class MultiAgentTransition:
    agents                   : dict[str, AgentTransition]
    dones                    : jp.ndarray
    truncations              : jp.ndarray
    critic_observations      : jp.ndarray
    next_critic_observations : jp.ndarray
    advantages               : jp.ndarray | None = None
    returns                  : jp.ndarray | None = None

@struct.dataclass
class RunningMeanStd:
    mean  : jp.ndarray
    var   : jp.ndarray
    count : jp.ndarray


class EpisodeTotals(NamedTuple):
    rewards : jp.ndarray
    lengths : jp.ndarray
    metrics : dict


@struct.dataclass
class CustomTrainState(TrainState):
    normaliser_params: dict | RunningMeanStd
