"""Preview or fit the frozen SuperSample scorer from ReacherHard DP replay."""

import argparse
import json
from pathlib import Path

from learning.publication.io import read_json
from tools.run_drlr_baseline import ROOT, check_output_location


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("runs/supersample/reacher-hard-reference"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Fit and save the flow")
    args = parser.parse_args(argv)
    bootstrap = args.reference.expanduser().resolve() / "bootstrap"
    output = args.output.expanduser().resolve()
    settings = read_json(ROOT / "configs/research/reacher_hard_supersample.json")[
        "flow"
    ]
    try:
        if not args.run:
            print(
                json.dumps(
                    {
                        "bootstrap": str(bootstrap),
                        "output": str(output),
                        "flow": settings,
                    },
                    indent=2,
                )
            )
            return 0
        check_output_location(output.parent)
        from learning.sweeps.supersample import fit_flow

        print(
            json.dumps(fit_flow(bootstrap, output, settings), indent=2, allow_nan=False)
        )
    except (OSError, KeyError, ValueError, FloatingPointError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
