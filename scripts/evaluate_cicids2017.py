"""Verify a frozen CIC study; fitting requires an explicit --execute flag."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.cicids2017_binary import BinaryProtocol, build_evaluation, make_plan  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--membership-study", type=Path, required=True)
    parser.add_argument("--expected-membership-sha256", required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory outside the repository and input directories")
    parser.add_argument("--attempted-policy", required=True, choices=("observed-behaviour", "attack-intent"))
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    parser.add_argument("--without-lightgbm", action="store_true", help="Explicitly record a different candidate roster")
    parser.add_argument("--execute", action="store_true", help="Fit models and score the frozen test after selection")
    args = parser.parse_args(argv)
    protocol = BinaryProtocol(args.attempted_policy, workers=args.workers, include_lightgbm=not args.without_lightgbm)
    values = (args.membership_study, args.raw_dir, args.output_dir, PROJECT_ROOT, args.expected_membership_sha256, protocol)
    if args.execute:
        print(f"New binary study saved to {build_evaluation(*values)}")
    else:
        plan, _ = make_plan(*values)
        print(json.dumps(plan, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
