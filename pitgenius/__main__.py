"""Command line, run from anywhere:

    python -m pitgenius pull [puller options]      raw OpenF1 data -> data/openf1/   (resumable)
    python -m pitgenius clean [cleaner options]    data/openf1/ -> data/clean/ (CSV), then the Parquet store
    python -m pitgenius store                      rebuild the Parquet copies of data/clean/
    python -m pitgenius backtest [--no-write]      walk-forward backtest -> outputs/
    python -m pitgenius retrain [--force]          backtest + quality gate + save models/<version> + metrics/history.jsonl
    python -m pitgenius pull-upcoming              after qualifying: next race weekend -> data/openf1/upcoming/
    python -m pitgenius predict <folder>           predict that race -> outputs/upcoming/
    python -m pitgenius auto [--dry-run]           race-weekend automation: does whatever is due (run hourly)
    python -m pitgenius replay <race> [--speed 60] replay a stored race as a lap-by-lap feed (ticker)
    python -m pitgenius replay <race> --driver VER the live strategy engine's pit call for one car, lap by lap
    python -m pitgenius replay <race> --export     write outputs/replays/<race>.json for the website's live view
    python -m pitgenius evaluate-live              replay evaluation of the live strategy engine -> outputs/live_eval/
    python -m pitgenius train-rl                   train the RL pit-stop policy in the simulator -> models/rl/policy.pkl
    python -m pitgenius evaluate-rl                evaluate the RL policy (simulator + replays) -> outputs/rl_eval/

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
    bt.add_argument("--last-race", type=int, default=None, help="run as of this race_order (default: all races)")
    rt = sub.add_parser("retrain", help="backtest, check the quality gate, save a new model version, log metrics")
    rt.add_argument("--force", action="store_true", help="save the models even if the quality gate fails")
    rt.add_argument("--no-write", action="store_true", help="do not rewrite outputs/")
    rt.add_argument("--last-race", type=int, default=None, help="train as of this race_order (default: all races)")
    pu = sub.add_parser("pull-upcoming", help="after qualifying: fetch the next race weekend's pre-race data")
    pu.add_argument("--year", type=int, default=None)
    pu.add_argument("--meeting", type=int, default=None, help="meeting_key (default: the next race weekend)")
    pr = sub.add_parser("predict", help="predict a race that has not been run yet")
    pr.add_argument("folder", help="race folder (from pull-upcoming, or a past race folder with --last-race)")
    pr.add_argument("--laps", type=int, default=None, help="race lap count (default: last race at the circuit)")
    pr.add_argument("--last-race", type=int, default=None,
                    help="use only races up to this race_order (to replay a past race as if upcoming)")
    pr.add_argument("--fresh", action="store_true", help="fit the models now instead of using the saved version")
    au = sub.add_parser("auto", help="race-weekend automation (run hourly): after a race retrain, after qualifying predict")
    au.add_argument("--dry-run", action="store_true", help="only print what is due")
    rp = sub.add_parser("replay", help="replay a stored race as a time-ordered feed and print a ticker")
    rp.add_argument("race", help="race_order or a name like 2026_yas-marina-circuit")
    rp.add_argument("--speed", type=float, default=None, help="race seconds per wall second (default: no waiting)")
    rp.add_argument("--screen", type=int, default=0, metavar="N",
                    help="print the timing screen (order, gaps, tyres, status) every N laps instead of the ticker")
    rp.add_argument("--driver", default=None, help="driver code or number: print the strategy engine's call each lap")
    rp.add_argument("--export", action="store_true", help="write the replay for the website (outputs/replays/)")
    rp.add_argument("--drivers", default=None,
                    help="with --export: comma-separated codes or numbers for engine calls, 'all', or 'none' (default: top 3 on the grid)")
    ev = sub.add_parser("evaluate-live", help="evaluate the live strategy engine on replayed test races")
    ev.add_argument("--drivers", type=int, default=5, help="engine calls for the first N cars on the grid (default 5)")
    ev.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU count - 2)")
    ev.add_argument("--races", default=None, help="comma-separated race_orders (default: every simulated test race)")
    tr = sub.add_parser("train-rl", help="train the RL pit-stop policy in the multi-car simulator (races before the test window)")
    tr.add_argument("--rounds", type=int, default=3, help="Monte-Carlo control rounds (default 3)")
    tr.add_argument("--episodes", type=int, default=256, help="episodes per learning car and race per round (default 256)")
    tr.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU count - 2)")
    er = sub.add_parser("evaluate-rl", help="evaluate the RL policy on the test races (simulator and replays)")
    er.add_argument("--episodes", type=int, default=128, help="paired scenarios per car and race in the simulator (default 128)")
    er.add_argument("--drivers", type=int, default=5, help="replay calls for the first N cars on the grid (default 5)")
    er.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU count - 2)")
    er.add_argument("--races", default=None, help="comma-separated race_orders (default: every simulated test race)")
    args = parser.parse_args(argv)
    if args.command == "store":
        from . import store
        store.build()
    elif args.command == "backtest":
        from .pipeline import run_backtest
        run_backtest(write=not args.no_write, last_race=args.last_race)
    elif args.command == "retrain":
        from .retrain import retrain
        out = retrain(write=not args.no_write, last_race=args.last_race, force=args.force)
        if out["version"] is None:
            sys.exit(1)
    elif args.command == "evaluate-live":
        from .live.evaluate import run
        run(n_drivers=args.drivers, workers=args.workers,
            races=None if not args.races else [int(x) for x in args.races.split(",")])
    elif args.command == "train-rl":
        from .live.rl import train
        train(rounds=args.rounds, B=args.episodes, workers=args.workers)
    elif args.command == "evaluate-rl":
        from .live.rl_eval import run
        run(n_drivers=args.drivers, B=args.episodes, workers=args.workers,
            races=None if not args.races else [int(x) for x in args.races.split(",")])
    elif args.command == "auto":
        from .automation import auto
        auto(dry_run=args.dry_run)
    elif args.command == "replay":
        from . import dataset
        from .live.feed import ReplayFeed, find_race, ticker
        d = dataset.load()
        r = find_race(d, args.race)
        dr = d.dr[d.dr.race_order == r]

        def driver_number(x):
            hit = dr[(dr.driver_number.astype(str) == x) | (dr.name_acronym.astype(str).str.upper() == x.upper())]
            if hit.empty:
                sys.exit(f"driver {x} not in race {r}")
            return int(hit.driver_number.iloc[0])

        if args.export:
            from .live.export import export
            sel = (args.drivers or "").strip().lower()
            drivers = (None if not sel else [] if sel == "none" else [int(x) for x in dr.driver_number] if sel == "all"
                       else [driver_number(x.strip()) for x in args.drivers.split(",")])
            export(d, r, drivers)
        elif args.driver:
            from .live.engine import Engine, context, format_call
            from .live.state import RaceState
            races = d.races.set_index("race_order")
            drv = driver_number(args.driver)
            print(f"{races.loc[r, 'year']} {races.loc[r, 'circuit']}: building the pre-race models ...")
            eng, st = Engine(context(d, r)), RaceState()
            for m in ReplayFeed(d, r, speed=args.speed):
                st.update(m)
                if m.kind == "lap" and m.data["driver_number"] == drv:
                    call = eng.decide(st, drv)
                    if call:
                        print(format_call(call))
                elif m.kind == "pit" and m.data["driver_number"] == drv and m.data["tyre_change"]:
                    print(f"     team: pitted at the end of lap {m.data['lap_number']} -> {m.data['compound_after']}")
        elif not args.screen:
            ticker(ReplayFeed(d, r, speed=args.speed))
        else:
            from .live.state import RaceState, format_snapshot, hmm_params
            st, shown = RaceState(hmm_params(d, r)), 0
            for m in ReplayFeed(d, r, speed=args.speed):
                st.update(m)
                lap = st.snapshot()["lap"]
                if m.kind == "lap" and lap >= shown + args.screen and all(c.laps >= lap or c.retired for c in st.cars.values()):
                    shown = lap
                    print(format_snapshot(st.snapshot()), end="\n\n")
            print(format_snapshot(st.snapshot()))
    elif args.command == "pull-upcoming":
        from .ingest import upcoming
        upcoming.pull(year=args.year, meeting_key=args.meeting)
    elif args.command == "predict":
        from .predict import predict
        predict(args.folder, last_race=args.last_race, race_laps=args.laps,
                model_version=None if args.fresh else "latest")


if __name__ == "__main__":
    main()
