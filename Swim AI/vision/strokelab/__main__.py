"""Command line entry point."""

import sys


def run(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print("python -m vision.strokelab baseline       Reproduce the 054134 test")
        print("python -m vision.strokelab analyze VIDEO  Test another clip")
        print("Add --help to either command for options.")
        return 0
    try:
        if argv[0] == "baseline":
            from .baseline import main
        elif argv[0] == "analyze":
            from .analyze import main
        else:
            raise ValueError(
                "Choose baseline or analyze. See python -m vision.strokelab --help"
            )
        return main(argv[1:])
    except (OSError, ValueError, ModuleNotFoundError) as e:
        print("StrokeLab:", e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
