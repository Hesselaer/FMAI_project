"""Very simple module to add the aerobench package to the path"""

import sys
import os

aerobench_path = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "../../../AeroBenchVVPython"
    )
)

if os.path.isdir(aerobench_path):
    sys.path.append(aerobench_path)
else:
    raise FileNotFoundError(
        f"AeroBench directory not found: {aerobench_path}"
    )