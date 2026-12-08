"""Command line, run from anywhere:

    python -m pitgenius pull [puller options]      raw OpenF1 data -> data/openf1/   (resumable)
    python -m pitgenius clean [cleaner options]    data/openf1/ -> data/clean/ (CSV), then the Parquet store
    python -m pitgenius store                      rebuild the Parquet copies of data/clean/
    python -m pitgenius backtest [--no-write]      walk-forward backtest -> outputs/

Options after `pull` or `clean` are passed straight to those steps (use `pull --help` to list them).
"""
import argparse
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("pull", "clean"):
        if argv[0] == "pull":
            from .ingest import pull
            pull.main(argv[1:])
        else:
            from .ingest import clean
            clean.main(argv[1:])
            from . import store
            store.build()
        return

    parser = argparse.ArgumentParser(prog="python -m pitgenius", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pull", help="pull raw OpenF1 data (options: see `pull --help`)")
    sub.add_parser("clean", help="clean raw data and rebuild the Parquet store")
    sub.add_parser("store", help="rebuild the Parquet copies of data/clean/")
    bt = sub.add_parser("backtest", help="run the walk-forward backtest and write outputs/")
    bt.add_argument("--no-write", action="store_true", help="evaluate only, do not write outputs/")
    args = parser.parse_args(argv)
    if args.command == "store":
        from . import store
        store.build()
    elif args.command == "backtest":
        from .pipeline import run_backtest
        run_backtest(write=not args.no_write)


if __name__ == "__main__":
    main()
