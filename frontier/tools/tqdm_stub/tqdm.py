"""Minimal stand-in for tqdm (not installed in the Frontier environment): progress bar that does nothing."""
class tqdm:
    def __init__(self, *a, **k): pass
    def update(self, n=1): pass
    def close(self): pass
