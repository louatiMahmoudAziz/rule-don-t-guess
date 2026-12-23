import argparse
from pathlib import Path
from .compare import compare


def main():
    parser = argparse.ArgumentParser(description="Compare complete E1 through E7 runs offline.")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, help="Verify every pair score against the pinned data")
    parser.add_argument("--e1-model", help="Canonical Qwen3 ID for an opaque E1 alias")
    args = parser.parse_args()
    try:
        result = compare(args.runs, args.out, data=args.data, e1_model=args.e1_model)
        print(len(result["runs"]), "rows written to", args.out)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
