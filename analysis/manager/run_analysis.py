"""Run the manuscript analysis modules in their dependency order."""

import argparse
import subprocess
import sys

from analysis.utils.paths import OUTPUT, ROOT


def stages():
    """Return the existing analysis commands grouped by study component."""
    return {
        "primary": [
            ("primary_analysis",),
            ("primary_analysis", "--gad-mismatch-as-missing", "--out",
             str(OUTPUT / "gad_sensitivity")),
        ],
        "imputation": [
            ("mice_reference_a",),
            ("mice_updated",),
        ],
        "sensitivity": [
            ("baseline_sensitivity", "--task", "ols"),
            ("lmm_fit", "--start", "1", "--end", "50"),
            ("lmm_pool",),
            ("endpoint_sensitivity",),
            ("mnar_sensitivity",),
        ],
        "secondary": [
            ("secondary_exploratory",),
            ("clinical_change",),
        ],
        "quality": [("panas_quality",)],
        "safety": [("data_safety",)],
    }


def main():
    groups = stages()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["all", *groups])
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the commands without executing them.")
    args = parser.parse_args()
    selection = groups.values() if args.stage == "all" else [groups[args.stage]]

    for commands in selection:
        for module, *options in commands:
            cmd = [sys.executable, "-m", f"analysis.methods.{module}", *options]
            print("Running:", " ".join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
