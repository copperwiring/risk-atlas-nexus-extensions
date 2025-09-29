#!/usr/bin/env python3
"""
Main entry point for the Risk Policy Dataset Generator.
"""

import sys
import os

# Add pipeline directory to Python path
pipeline_dir = os.path.join(os.path.dirname(__file__), 'pipeline')
sys.path.insert(0, pipeline_dir)

# Import main function from pipeline module
from pipeline import main

if __name__ == "__main__":
    main()
