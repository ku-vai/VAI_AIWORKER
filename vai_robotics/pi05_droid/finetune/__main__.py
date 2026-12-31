"""Fine-tune pi05_droid on converted demonstrations, merge the result with its base and compare models."""

import argparse
import json
from pathlib import Path
import re

from ..models import INFO_FILE, MODELS, PUBLIC, find_model, find_training
from .setup import Setup, names


def _name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) or value.isdigit() or value == PUBLIC:
        raise argparse.ArgumentTypeError("use letters, digits, dots, dashes and underscores")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="pi05_droid.finetune", description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("list", help="show the setups and the saved models")

    droid = commands.add_parser("droid", help="download a random part of the public DROID dataset")
    droid.add_argument("--output", type=Path, required=True, help="new dataset directory")
    droid.add_argument("--episodes", type=int, required=True, help="about 30 MB on disk for each")
    droid.add_argument("--seed", type=int, default=0)

    train = commands.add_parser("train", help="fine-tune a model")
    train.add_argument("name", type=_name, help="new model name")
    train.add_argument("--setup", required=True, help=f"one of {', '.join(names())}, or a TOML file")
    train.add_argument("--data", type=Path, nargs="+", required=True, help="datasets written by convert")
    train.add_argument("--pretrain-data", type=Path, nargs="+", default=[], help="datasets written by droid")
    train.add_argument("--base", default=PUBLIC, help="public or merged model to start from, default %(default)s")
    train.add_argument("--holdout-episodes", type=int, default=0, metavar="N",
                       help="keep the last N episodes of each --data dataset for evaluation")
    train.add_argument("--save-every", type=int, default=500, metavar="STEPS")
    train.add_argument("--keep-every", type=int, metavar="STEPS", help="also keep these checkpoints, default only the last")
    train.add_argument("--workers", type=int, default=4, help="processes that read the data")
    train.add_argument("--resume", action="store_true", help="continue an interrupted training")

    merge = commands.add_parser("merge", help="average a training's result with its base (RETAIN)")
    merge.add_argument("model", help="training, or <training>/<step>")
    merge.add_argument("--alpha", type=float, nargs="+", required=True,
                       help="weight of the fine-tuned side, 0 to 1. 1 keeps the training's result. "
                            "One model is saved for each value")
    merge.add_argument("--only-language", action="store_true",
                       help="merge only the language model, and take the rest from the fine-tuned model")
    merge.add_argument("--follow", choices=["trained", "base"], default="trained",
                       help="whose way of following the arm actions the merged model gets, default %(default)s. "
                            "It only differs for joint position models")
    merge.add_argument("--name", type=_name, help="prefix of the new names, default the model's name")

    evaluate = commands.add_parser("evaluate", help="compare the predictions of models on demonstrations")
    evaluate.add_argument("models", nargs="+")
    evaluate.add_argument("--data", type=Path, nargs="+", required=True)
    evaluate.add_argument("--holdout-episodes", type=int, default=0, metavar="N",
                          help="use only the last N episodes of each dataset, as held out in the training")
    evaluate.add_argument("--samples", type=int, default=100, help="frames per dataset, default %(default)s")
    evaluate.add_argument("--output", type=Path, help="also write the rows to this JSON file")
    args = parser.parse_args(argv)
    for key in ("save_every", "keep_every", "samples"):
        if getattr(args, key, None) is not None and getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive.")
    if args.mode == "train" and args.keep_every and args.keep_every % args.save_every:
        parser.error("--keep-every must be a multiple of --save-every.")
    if args.mode == "merge" and not all(0 <= alpha <= 1 for alpha in args.alpha):
        parser.error("--alpha must be from 0 to 1.")
    return args


def _list():
    print("Setups")
    for name in names():
        setup = Setup.load(name)
        print(f"  {name:18s} trains {setup.trains}, {setup.steps} steps, task share {setup.task_share:g}")
    print(f"Models in {MODELS}")
    for path in sorted(MODELS.iterdir()) if MODELS.is_dir() else ():
        try:
            info = (find_model if (path / INFO_FILE).is_file() else find_training)(path).info
        except ValueError:
            continue
        detail = f"alphas {info['alphas']}" if info["kind"] == "merged" else f"step {info['step']}"
        print(f"  {path.name:30s} {info['kind']}, setup {info['setup_name']}, {detail}, from {info['base']['name']}")


def _merge(args):
    from .merge import PARTS, merge

    model = find_training(args.model)
    if args.only_language and model.info["trains"] == "no_language":
        raise ValueError(f"The language model of {model.name} was not trained, so there is nothing to merge.")
    for alpha in args.alpha:
        alphas = dict.fromkeys(PARTS, alpha)
        if args.only_language:
            alphas = {"vision": 1., "language": alpha, "action": 1.}
        name = f"{args.name or model.name}-{'language' if args.only_language else 'alpha'}{alpha:g}"
        print(f"Saved {merge(model.path, name, alphas, args.follow)}", flush=True)


def _evaluate(args):
    from .data import Demonstrations
    from .evaluate import evaluate

    models = [find_model(name) for name in args.models]
    if args.output and args.output.exists():
        raise ValueError(f"{args.output} already exists.")
    data = [Demonstrations(path, holdout=args.holdout_episodes) for path in args.data]
    rows = []
    for model in models:
        for row in evaluate(model, data, samples=args.samples):
            rows.append(row)
            print(" | ".join(f"{key} {value}" for key, value in row.items()), flush=True)
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def run(args):
    if args.mode == "list":
        _list()
    elif args.mode == "droid":
        from .droid import download_droid

        counts = download_droid(args.output, args.episodes, args.seed)
        print("Saved {} episodes and {} frames to {}".format(*counts, args.output))
    elif args.mode == "train":
        from .train import train

        train(args.name, Setup.load(args.setup), Path(args.setup).stem, args.data, pretrain_data=args.pretrain_data,
              base=args.base, holdout=args.holdout_episodes, save_every=args.save_every, keep_every=args.keep_every,
              workers=args.workers, resume=args.resume)
    else:
        {"merge": _merge, "evaluate": _evaluate}[args.mode](args)


def main(argv=None):
    try:
        run(parse_args(argv))
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
