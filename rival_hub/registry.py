from rival_hub.environment.sumo.env import Sumo
from rival_hub.environment.sumo.play import Sumo_Play

TRAIN_ENV_REGISTRY = {
    "sumo": Sumo,
}

PLAY_ENV_REGISTRY = {
    "sumo": Sumo_Play,
}
