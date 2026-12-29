#!/usr/bin/env python3
"""Serve the Atlas Python workbench's local graphical interface."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from atlas_workbench.dashboard_server import main
if __name__=="__main__":sys.exit(main())
