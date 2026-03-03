#!/usr/bin/env python
"""Entry point — run from anywhere: python start.py [--port 8100] [--models base,base_hq]"""

import os
import sys

# Ensure the project root is on the path so the `server` package resolves
_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

from server.app import main

if __name__ == "__main__":
    main()
