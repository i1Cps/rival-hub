from pathlib import Path

from orbax import checkpoint as ocp

from .custom_types import RunningMeanStd
from .network import ActorNetwork


def find_checkpoint(models_dir: Path, run_dir=None) -> Path:
    run_pattern = f"{models_dir.name}-*"
    if run_dir is None:
        runs = sorted(models_dir.glob(run_pattern), reverse=True)
    else:
        runs = [Path(run_dir)]

    for run in runs:
        snapshots = [path for path in (run / "checkpoints").glob("*") if path.name.isdecimal()]
        for checkpoint in [run / "model", *sorted(snapshots, reverse=True)]:
            if (checkpoint / "_CHECKPOINT_METADATA").is_file():
                return checkpoint.resolve()

    raise FileNotFoundError(f"No completed checkpoint in {run_dir or models_dir / run_pattern}")


def load_actors(checkpoint_path: Path):
    with ocp.StandardCheckpointer() as checkpointer:
        checkpoint = checkpointer.restore(checkpoint_path)

    actor_params = checkpoint["actor_params"]
    actors = {}
    normalisers = {}
    for agent, params in actor_params.items():
        layers = params["params"]
        widths = tuple(layers[f"Dense_{i}"]["bias"].size for i in range(len(layers)))
        actors[agent] = ActorNetwork(widths[:-1], widths[-1])
        normalisers[agent] = RunningMeanStd(**checkpoint["actor_normaliser_params"][agent])

    return actors, actor_params, normalisers
