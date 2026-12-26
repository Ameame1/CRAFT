#!/usr/bin/env python3
"""Audit an independently trained 1.5B v1 no-judge checkpoint using Stage E."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.rscraft.stage_e_eval import main


if __name__ == '__main__':
    main(label='1p5b_nojudge_v1')
