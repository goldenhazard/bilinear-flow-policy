"""The MuJoCo models are complete: every file that a model names is there. Works without the simulator."""
import re
from pathlib import Path

import pytest

MODELS = Path(__file__).resolve().parents[2] / "third_party"
TOP = ["mj_envs/hand_manipulation_suite/assets/DAPG_relocate.xml",
       "mj_envs/hand_manipulation_suite/assets/DAPG_pen.xml",
       "metaworld/envs/assets_v2/sawyer_xyz/sawyer_push_v2.xml"]


def files_of(model, top):
    """All files that a model needs. Included models and their files are relative to the folder of the first one."""
    text = re.sub(r"<!--.*?-->", "", model.read_text(), flags=re.S)
    folders = {name: folder for name, folder in re.findall(r"(\w+dir)\s*=\s*[\"']([^\"']+)", text)}
    for tag, name in re.findall(r"<(\w+)[^>]*?\sfile\s*=\s*[\"']([^\"']+)", text):
        if tag == "include":
            yield from files_of(top / name, top)
        yield top / folders.get(f"{tag}dir", "") / name


@pytest.mark.parametrize("name", TOP)
def test_model_is_complete(name):
    model = MODELS / name
    files = set(files_of(model, model.parent))
    assert len(files) > 5 and not [str(file) for file in files if not file.exists()]
