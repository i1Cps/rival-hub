"""Export the deterministic actors from a saved inference checkpoint."""

# uv run --no-project --with jax2onnx==0.20.0 python -m rival_hub.multi_agent_algorithm.exporter <checkpoint_dir> <output_dir>

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
from jax import numpy as jp
from jax2onnx import to_onnx
from orbax import checkpoint as ocp

from .network import ActorNetwork


def export_actor(actor, weights, normaliser, path):
    """Write one self-contained ONNX file that accepts raw observations."""
    def predict(observations):
        std = jp.sqrt(normaliser["var"] + 1e-8)
        observations = (observations - normaliser["mean"]) / std
        return jp.tanh(actor.apply(weights, observations))

    to_onnx(
        predict,
        [("batch", normaliser["mean"].size)],
        input_names=["observations"],
        output_names=["actions"],
        opset=17,
        return_mode="file",
        output_path=str(path),
        export_mode="web",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Saved inference checkpoint directory")
    parser.add_argument("output", type=Path, help="New directory for the two ONNX files")
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve()
    output_dir = args.output.resolve()
    if output_dir.exists():
        parser.error(f"Output directory already exists: {output_dir}")

    sharding = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    with ocp.StandardCheckpointer() as checkpointer:
        metadata = checkpointer.metadata(checkpoint_path).item_metadata
        target = jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding),
            metadata.tree,
        )
        checkpoint = checkpointer.restore(checkpoint_path, target)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        bundle = Path(temporary) / "onnx"
        bundle.mkdir()
        for agent in ("red", "blue"):
            weights = checkpoint["actor_params"][agent]
            normaliser = checkpoint["actor_normaliser_params"][agent]
            layers = weights["params"]
            sizes  = [layers[f"Dense_{i}"]["bias"].size for i in range(len(layers))]
            actor  = ActorNetwork(tuple(sizes[:-1]), sizes[-1])
            export_actor(actor, weights, normaliser, bundle / f"{agent}.onnx")
        bundle.rename(output_dir)
    print(f"Saved red.onnx and blue.onnx to {output_dir}")


if __name__ == "__main__":
    main()
