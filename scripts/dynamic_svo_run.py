# Entry point for background runs started from the runner notebook.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from dynamic_svo import runs  # noqa: E402

if __name__ == '__main__':
    sys.exit(runs.cli(sys.argv[1:]))
