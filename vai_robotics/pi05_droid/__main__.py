"""Download or serve OpenPI's pi05_droid and pi05_droid_jointpos checkpoints."""

import argparse
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    # Forward pre-existing robot commands without importing the adapter for model tools.
    if argv and argv[0] in ("sim", "check", "shadow", "real", "convert"):
        from .ur5e.__main__ import main as ur5e_main

        return ur5e_main(argv)

    parser = argparse.ArgumentParser(
        prog="pi05_droid", description=__doc__,
        epilog="For sim, check, shadow, real and convert see python -m vai_robotics.pi05_droid.ur5e --help. "
               "For fine-tuning and merging see python -m vai_robotics.pi05_droid.finetune --help.",
    )
    commands = parser.add_subparsers(dest="mode", required=True)
    download = commands.add_parser("download", help="download or verify a public checkpoint and the tokenizer")
    download.add_argument("checkpoint", nargs="?", default="pi05_droid", choices=["pi05_droid", "pi05_droid_jointpos"],
                          help="default %(default)s")
    server = commands.add_parser("serve", help="keep a local OpenPI server running")
    server.add_argument("--port", type=int, default=8805)
    server.add_argument("--model", default="pi05_droid", help="public or merged model, default %(default)s")
    args = parser.parse_args(argv)
    try:
        if args.mode == "download":
            from .download import main as download

            return download(args.checkpoint)
        if not 1 <= args.port <= 65535:
            parser.error("Specify a valid TCP port.")
        from .serve import serve

        return serve(args.port, args.model)
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
