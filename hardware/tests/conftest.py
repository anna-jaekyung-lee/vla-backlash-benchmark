import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("scripts", "analysis"):
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", d)))
