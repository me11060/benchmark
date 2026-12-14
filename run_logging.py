import importlib
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_xla

name = sys.argv[1]

hlo_translate = Path.home() / "xla/bazel-bin/xla/hlo/tools/hlo-translate"
hlo_opt = Path.home() / "xla/bazel-bin/xla/tools/hlo-opt"
logs = Path("algsimp_logs") / name

subprocess.run([sys.executable, "install.py", name], check=True)

module = importlib.import_module(f"torchbenchmark.models.{name}")
try:
    model, inputs = module.Model(test="train", device="cpu").get_module()
except NotImplementedError:
    model, inputs = module.Model(test="eval", device="cpu").get_module()

if isinstance(inputs, dict):
    args, kwargs = (), inputs
elif isinstance(inputs, tuple):
    args, kwargs = inputs, {}
elif isinstance(inputs, list):
    args, kwargs = tuple(inputs), {}
else:
    args, kwargs = (inputs,), {}

exported = torch.export.export(model, args, kwargs)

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
torch.export.save(exported, logs / "exported_program.pt2")
(logs / "stablehlo.mlir").write_text(stablehlo.get_stablehlo_text())
(logs / "stablehlo.mlir.bc").write_bytes(stablehlo.get_stablehlo_bytecode())
(logs / "before.hlo").write_text(hlo)
(logs / "after.hlo").write_text(result.stdout)
(logs / "stderr.log").write_text(result.stderr)
(logs / "rules.log").write_text(rules + "\n" if rules else "")
