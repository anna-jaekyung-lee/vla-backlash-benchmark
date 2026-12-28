# Lets pytest import the analysis scripts without installing a package.
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
