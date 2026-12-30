"""Export and verify deterministic normalized PPO actions for offline inference."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
from stable_baselines3 import PPO


class DeterministicActor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, observation):
        actions, _, _ = self.policy(observation, deterministic=True)
        return torch.clamp(actions, -1.0, 1.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args(argv)
    if args.output.suffix != ".onnx":
        parser.error("--output requires an .onnx filename")
    model = PPO.load(args.model, device="cpu")
    actor = DeterministicActor(model.policy).eval()
    sample = torch.zeros((1, int(model.observation_space.shape[0])), dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        artifact = Path(work) / args.output.name
        torch.onnx.export(actor, sample, artifact, input_names=["observation"],
                          output_names=["action"], dynamic_axes={"observation": {0: "batch"},
                          "action": {0: "batch"}}, opset_version=args.opset, dynamo=False)
        onnx.checker.check_model(artifact)
        observations = np.random.default_rng(0).normal(size=(4, sample.shape[1])).astype(np.float32)
        expected, _ = model.predict(observations, deterministic=True)
        runtime = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
        actions, = runtime.run(["action"], {"observation": observations})
        np.testing.assert_allclose(actions, expected, atol=1e-5, rtol=1e-5)
        artifact.replace(args.output)
    print(f"Exported and verified {args.output}")


if __name__ == "__main__":
    main()
