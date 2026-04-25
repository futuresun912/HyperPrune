"""Vendored third-party code.

Currently contains:

  * ``sparsegpt.py`` — the SparseGPT implementation, originally from
    https://github.com/IST-DASLab/sparsegpt (Apache 2.0).  This copy is
    redistributed via the Wanda repository
    (https://github.com/locuslab/wanda) and is included here so HyperPrune
    can be installed and run without cloning a separate repository.

If you already have the upstream Wanda repo cloned, set the
``WANDA_PATH`` environment variable to that directory and the SparseGPT
import in :mod:`prune` will pick up the upstream copy instead.
"""
