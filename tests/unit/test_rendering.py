"""MuJoCo renders on the GPU, whatever was imported before it. Libraries of the environment must not mix with those
of the graphics driver: then rendering crashes, or waits for the Enter key, depending on the order of the imports."""
import subprocess
import sys

import pytest
import torch

pytest.importorskip("mujoco_py")

CODE = """
import {first}
import numpy as np
from domains.mujoco_based_sim.tasks import Relocate
import {last}
task = Relocate()
task.reset({{"goal": np.array([0, 0, 0.2])}})
print("mean of the image:", task.render("view_1").mean())
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("first, last", [("numpy", "torchvision"), ("torchvision", "numpy"), ("bfp.commands", "timm")])
def test_rendering_after_other_imports(first, last):
    run = subprocess.run([sys.executable, "-c", CODE.format(first=first, last=last)], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL, timeout=120)
    assert run.returncode == 0, (run.stdout + run.stderr)[-500:]
    assert 60 < float(run.stdout.split("mean of the image:")[1].split()[0]) < 70
