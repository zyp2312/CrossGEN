"""The crossgen command line interface."""
import argparse
import json
from utils.config import load_config, select_variant


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python main.py", description="CrossGEN research code")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Convert a selected NPY/NPZ dataset")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--dataset", required=True)
    prepare.add_argument("--key", default="data")
    prepare.add_argument("--channel", type=int, default=0)
    prepare.add_argument("--sampling-minutes", type=float, default=5)
    split = commands.add_parser("make-split", help="Generate a new, explicitly non-archival node split")
    split.add_argument("--nodes", type=int, required=True)
    split.add_argument("--coverage", type=float, required=True)
    split.add_argument("--node-seed", type=int, default=0)
    split.add_argument("--output", required=True)
    for name in ("pretrain", "train"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--config", required=True)
        cmd.add_argument("--data", required=True)
        cmd.add_argument("--output", required=True)
        cmd.add_argument("--device", default="cpu")
        cmd.add_argument("--seed", type=int)
        cmd.add_argument("--epochs", type=int, default=50 if name == "pretrain" else None)
        cmd.add_argument("--resume", action="store_true")
        if name == "train":
            cmd.add_argument("--variant", choices=("stfit", "nt", "crossgen-w", "crossgen"))
            cmd.add_argument("--coverage", type=float)
            cmd.add_argument("--split")
            cmd.add_argument("--source-checkpoint")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--eval-seed", type=int)
    summary = commands.add_parser("summarize")
    summary.add_argument("results", nargs="+")
    summary.add_argument("--output", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("--config", required=True)
    demo.add_argument("--output", required=True)
    batch = commands.add_parser("batch", help="Print or execute the configured paper experiments")
    batch.add_argument("--matrix", required=True)
    batch.add_argument("--config-dir", default="configs")
    batch.add_argument("--data-root", required=True)
    batch.add_argument("--checkpoint-root", required=True)
    batch.add_argument("--split-root", required=True)
    batch.add_argument("--output", required=True)
    batch.add_argument("--device", default="cpu")
    batch.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            from utils.data import prepare_data
            result = prepare_data(args.input, args.output, args.dataset, args.channel, args.key, args.sampling_minutes)
        elif args.command == "make-split":
            from utils.data import generate_split
            result = generate_split(args.nodes, args.coverage, args.node_seed, args.output)
        elif args.command in ("train", "pretrain"):
            from utils.train import run_training
            cfg = load_config(args.config)
            if args.command == "train":
                cfg = select_variant(cfg, args.variant or cfg["variant"])
                if args.coverage is not None:
                    cfg["coverage"] = args.coverage
            for key in ("seed", "epochs"):
                if getattr(args, key) is not None:
                    cfg[key] = getattr(args, key)
            result = run_training(cfg, args.data, args.output, getattr(args, "split", None),
                                  getattr(args, "source_checkpoint", None), args.device,
                                  "pretrain" if args.command == "pretrain" else "adapt", args.resume)
        elif args.command == "evaluate":
            from utils.train import evaluate_checkpoint
            result = evaluate_checkpoint(args.checkpoint, args.data, args.output, args.device, args.eval_seed)
        elif args.command == "summarize":
            from utils.metrics import summarize
            result = summarize(args.results, args.output)
        elif args.command == "demo":
            from utils.demo import run_demo
            result = run_demo(load_config(args.config), args.output)
        else:
            from utils.experiments import batch_experiments
            result = batch_experiments(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, f"main.py: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
