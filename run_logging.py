import importlib
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy
import torch
import torch_xla


class WrappedModel(torch.nn.Module):
    def __init__(self, model, keys) -> None:
        super().__init__()
        self.model = model
        self.keys = tuple(keys)

    def forward(self, *args):
        return self.model(**dict(zip(self.keys, args)))


name = sys.argv[1]

hlo_translate = Path.home() / "xla/bazel-bin/xla/hlo/tools/hlo-translate"
hlo_opt = Path.home() / "xla/bazel-bin/xla/tools/hlo-opt"
logs = Path("algsimp_logs") / name

subprocess.run([sys.executable, "install.py", name], check=True)

torch.serialization.add_safe_globals(
    [(numpy._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct")]
)

module = importlib.import_module(f"torchbenchmark.models.{name}")
try:
    model, inputs = module.Model(test="train", device="cpu").get_module()
except NotImplementedError:
    model, inputs = module.Model(test="eval", device="cpu").get_module()

if isinstance(inputs, Mapping):
    model = WrappedModel(model, inputs.keys())
    args = tuple(inputs.values())
elif isinstance(inputs, tuple):
    args = inputs
elif isinstance(inputs, list):
    args = tuple(inputs)
else:
    args = (inputs,)

exported = torch.export.export(model, args)

stablehlo = torch_xla.stablehlo.exported_program_to_stablehlo(exported)

hlo = subprocess.run(
    [str(hlo_translate), "-mlir-to-hlo"],
    input=stablehlo.get_stablehlo_bytecode(),
    text=False,
    capture_output=True,
    check=True,
).stdout.decode()

env = os.environ.copy()
env["TF_CPP_MIN_LOG_LEVEL"] = "0"

result = subprocess.run(
    [str(hlo_opt), "--platform=cpu", "--format=hlo", "--stage=hlo", "-"],
    input=hlo,
    text=True,
    capture_output=True,
    env=env,
    check=True,
)

rules = "\n".join(
    line.split("[ALGSIMP_RULE]", 1)[1].strip()
    for line in result.stderr.splitlines()
    if "[ALGSIMP_RULE]" in line
)

logs.mkdir(parents=True, exist_ok=True)
(logs / "exported_program.txt").write_text(str(exported))
(logs / "stablehlo.mlir").write_text(stablehlo.get_stablehlo_text())
(logs / "stablehlo.mlir.bc").write_bytes(stablehlo.get_stablehlo_bytecode())
(logs / "before.hlo").write_text(hlo)
(logs / "after.hlo").write_text(result.stdout)
(logs / "stderr.log").write_text(result.stderr)
(logs / "rules.log").write_text(rules + "\n" if rules else "")
