"""Expand the experiment matrix into explicit, independently recorded runs."""
from pathlib import Path
import json
import shlex
import subprocess
import sys


def batch_experiments(args):
    matrix = json.loads(Path(args.matrix).read_text())
    tasks = []
    for experiment in matrix["experiments"]:
        source, target = experiment["source"], experiment["target"]
        for seed in matrix["model_seeds"]:
            output = Path(args.output) / f"{source}_to_{target}" / f"seed-{seed}"
            task = [sys.executable, str(Path(__file__).resolve().parents[1] / "main.py"),
                    "train", "--config",
                    str(Path(args.config_dir) / f"{target.lower()}.yaml"),
                    "--data", str(Path(args.data_root) / target),
                    "--split", str(Path(args.split_root) / f"{target}_10.json"),
                    "--source-checkpoint", str(Path(args.checkpoint_root) / source / "best.pt"),
                    "--seed", str(seed), "--device", args.device, "--output", str(output)]
            tasks.append(task)
    if args.execute:
        # Check every material before launching any long run.
        for task in tasks:
            for option in ("--config", "--split", "--source-checkpoint"):
                path = Path(task[task.index(option) + 1])
                if not path.is_file():
                    raise FileNotFoundError(f"Batch material missing: {path}")
            if not (Path(task[task.index("--data") + 1]) / "manifest.json").is_file():
                raise FileNotFoundError("Batch data directory lacks manifest.json")
        for task in tasks:
            subprocess.run(task, check=True)
    return {"runs": len(tasks), "executed": args.execute,
            "commands": [shlex.join(task) for task in tasks]}

