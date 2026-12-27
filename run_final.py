"""Reproduce all tables from raw records in a single run."""
from explore import explore
from evaluate import PATHS, search, final
if __name__=='__main__':
    explore()
    final({p:search(p) for p in PATHS})
