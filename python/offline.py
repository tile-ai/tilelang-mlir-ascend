"""Entry point with the npm-bundled Python package on the module path."""
import sys

if sys.version_info < (3, 10):
    sys.exit("Offline analysis requires Python 3.10 or newer")

from tilelang_harness.cli import main

sys.exit(main())
