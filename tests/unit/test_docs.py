"""The example in docs/new_task.md works as it is printed there."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_new_task_of_the_docs(tmp_path):
    for folder in ("src", "configs", "domains"):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns("__pycache__"))
    text = (ROOT / "docs" / "new_task.md").read_text()
    tasks, phases, data, config, _ = re.findall(r"```(?:python|yaml)\n(.*?)```", text, flags=re.S)
    commands = re.search(r"Then all commands work:\n\n```bash\n(.*?)```", text, flags=re.S).group(1).splitlines()

    new = tmp_path / "domains" / "example"
    (new / "configs" / "task").mkdir(parents=True)
    (new / "tasks.py").write_text(tasks)
    (new / "phases.py").write_text(phases)
    (new / "configs" / "task" / "reach.yaml").write_text(config)
    train = tmp_path / "configs" / "train.yaml"
    path = "    - file://${oc.env:BFP_ROOT}/domains/toy_problem/configs\n"
    assert path in train.read_text()
    train.write_text(train.read_text().replace(path, path + path.replace("toy_problem", "example")))

    def run(code, *words):
        env = {**os.environ, "PYTHONPATH": f"{tmp_path / 'src'}{os.pathsep}{tmp_path}"}
        done = subprocess.run([sys.executable, "-c", code, *words], cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True)
        assert done.returncode == 0, done.stdout[-3000:]

    run(data)
    (name, *train_words), (name_2, *test_words) = map(str.split, commands)
    assert (name, name_2) == ("bfp-train", "bfp-eval")
    run("from bfp.commands import train; train()", *train_words, "device=cpu")
    run("from bfp.commands import evaluate_checkpoint as e; e()", *test_words, "device=cpu")
    results = json.loads((tmp_path / test_words[0].split("=")[1]).with_suffix(".json").read_text())["results"]
    assert results["in_dist"]["success_rate"] >= 0.8 and results["ood"]["success_rate"] >= 0.8
