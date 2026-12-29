#!/usr/bin/env python3
"""Offline Atlas Tiny CLI: run with --help, init, then shell."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from atlas_workbench.cli import main
if __name__=="__main__": sys.exit(main())
