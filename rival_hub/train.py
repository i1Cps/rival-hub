import os
import argparse
import warp as wp
import jax
import json
import datetime
import functools
from pathlib import Path
from orbax import checkpoint as ocp
from mujoco_playground import registry
from rival_hub.multi_agent_algorithm.main import train

# Import registry file to initialise all environments
from rival_hub import registry as registry_init

# Tell XLA to use Triton GEMM, this improves steps/sec by ~30% on some GPUs
xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += " --xla_gpu_triton_gemm_any=True"
os.environ["XLA_FLAGS"] = xla_flags
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["MUJOCO_GL"] = "egl"
wp.config.quiet = True


def save_inference_model(actor_train_state, model_path: Path):
    """Save both actors and their observation normalisers for playback"""
    model_path = model_path.resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    params_by_agent = {agent: actor_train_state.params[f"{agent}_params"] for agent in ("red", "blue")}

    inference_checkpoint = {
        "actor_params"            : {agent: params_by_agent[agent]["weights"] for agent in ("red", "blue")},
        "action_log_std"          : {agent: params_by_agent[agent]["log_action_stds"] for agent in ("red", "blue")},
        "actor_normaliser_params" : {agent: actor_train_state.normaliser_params[agent] for agent in ("red", "blue")},
    }
    with ocp.StandardCheckpointer() as checkpointer:
        checkpointer.save(model_path, inference_checkpoint)
        checkpointer.wait_until_finished()
    print(f"Saved inference model to {model_path}")


def main(args):
    """Run training and evaluation for the specified environment"""

    gpu = jax.devices("gpu")[0]
    print(f"JAX using GPU: {gpu.device_kind} (platform={gpu.platform}, id={gpu.id})")

    env_name = args.env

    # Load the options for specific environment
    with open(Path(__file__).parent / "environment" / env_name / "options.json") as f:
        options = json.load(f)

    ppo_options    = options["ppo"]
    engine_options = options["engine"]

    # Prepare PPO arguments
    training_params = dict(ppo_options)
    seed = training_params.pop("seed")

    # Apply sim options
    env_cfg            = registry.get_default_config(env_name)
    env_cfg["impl"]    = engine_options["impl"]
    env_cfg["sim_dt"]  = engine_options["sim_dt"]
    env_cfg["ctrl_dt"] = engine_options["ctrl_dt"]
    env_cfg["episode_length"] = ppo_options["episode_length"]

    env = registry.load(env_name, config=env_cfg)

    config = {"env": env_name, **options}
    option_width = max(map(len, (*engine_options, *ppo_options)))
    print(f"\nEnvironment  {config['env']}")
    for section, heading in (("engine", "ENGINE"), ("ppo", "PPO")):
        print(f"\n{heading}")
        for name, value in config[section].items():
            print(f"  {name:<{option_width}}  {value}")
    print(flush=True)

    now       = datetime.datetime.now()
    timestamp = now.strftime("%Y%m%d-%H%M%S")
    exp_name  = f"{env_name}-{timestamp}"

    models_dir     = Path(__file__).resolve().parent / "models" / env_name
    run_models_dir = models_dir / exp_name
    run_models_dir.mkdir(parents=True, exist_ok=False)

    def save_periodic_checkpoint(iteration, actor_train_state):
        if iteration % 100 == 0:
            checkpoint_path = run_models_dir / "checkpoints" / f"{iteration:06d}"
            save_inference_model(actor_train_state, checkpoint_path)

    train_fn = functools.partial(train, save_checkpoint=save_periodic_checkpoint, **training_params)

    project  = "rival-hub"
    run_name = f"{env_name} {now:%Y-%m-%d %H:%M:%S}"

    if args.use_wandb:
        import wandb

        with wandb.init(
            project  = project,
            name     = run_name,
            config   = config,
            settings = wandb.Settings(quiet=True, console="off"),
        ) as run:
            actor_train_state, _ = train_fn(environment=env, rng=seed, log_metrics=run.log)
    else:
        actor_train_state, _ = train_fn(environment=env, rng=seed)

    save_inference_model(actor_train_state, run_models_dir / "model")

    print("Done training.")


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="sumo")
    parser.add_argument("--no_wandb", dest="use_wandb", action="store_false", help="Disable WandB logging")
    main(parser.parse_args())


if __name__ == "__main__":
    cli()
