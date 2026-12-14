"""Desktop by default, headless run when a source video is specified."""

import argparse
import json
from pathlib import Path
from zebrai import __version__
from zebrai.config import default_output, defaults


def main():
    parser = argparse.ArgumentParser(prog="python -m zebrai")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--self-test", type=Path, metavar="REPORT", help="Test desktop, model and exports"
    )
    parser.add_argument("video", nargs="?")
    parser.add_argument("--corners", type=float, nargs=8, metavar="PX")
    parser.add_argument(
        "--side",
        choices=["left", "right"],
        help="NTT slanted side, defaults to rectangle if omitted",
    )
    parser.add_argument("--division", type=float, default=0.5)
    parser.add_argument("--output", default=str(default_output()))
    parser.add_argument("--group", default="Control")
    parser.add_argument("--number", type=int, default=1)
    parser.add_argument("--model")
    parser.add_argument("--seconds", type=float, default=300, help="0 for entire video")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--preview-video", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        from zebrai.diagnostics import self_test

        return self_test(args.self_test)
    if not args.video:
        from zebrai.desktop import launch

        launch()
        return
    if not args.corners:
        parser.error("Provide --corners in original pixels")
    from zebrai.geometry import Calibration
    from zebrai.session import run

    cfg = defaults()
    cfg["paths"].update(
        video_path=str(Path(args.video).resolve()),
        output_base_path=args.output,
        video_output_name=args.group,
    )
    if args.model:
        cfg["paths"]["model_path"] = args.model
    if args.side:
        cfg["tank"]["tank_shape"] = "trapezoid"
    cfg["recording"].update(max_record_time=args.seconds or float("inf"), skip_frames=args.stride)
    cfg["features"]["save_preview_video"] = args.preview_video
    cal = Calibration(
        list(zip(args.corners[::2], args.corners[1::2])), args.side or "left", args.division
    )
    try:
        result = run(cfg, cal, number=args.number)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result.summary, ensure_ascii=False))


if __name__ == "__main__":
    import multiprocessing
    import os
    import sys

    multiprocessing.freeze_support()
    if getattr(sys, "frozen", False):
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", MPLBACKEND="Agg")
        # Windows GUI executables have no attached console.
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = sys.stdout
    main()
