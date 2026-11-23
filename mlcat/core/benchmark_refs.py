"""Literature reference accuracies for foundation MLIPs (UMA / MACE / ...).

Shown on the DFT Dataset page beside a user's own benchmark as a ROUGH scale
reference, including the test-set sizes reported in the papers.

IMPORTANT — read before trusting these numbers:
  * Each row is the accuracy a paper reports on ITS OWN held-out test set, which
    is a DIFFERENT data distribution from your DFT folder. So these are only an
    order-of-magnitude guide, NOT a like-for-like score against your numbers.
  * Energy/force units differ per row (eV/atom vs eV vs kcal/mol). Compare only
    rows whose unit matches your metric.
  * Values are APPROXIMATE (taken from the cited papers / leaderboards and shown
    with a leading "~"). Verify against the cited source and edit this one file
    to correct any number for your records.

Each entry:
  model   : model name / variant
  family  : "UMA" | "MACE" | ...
  dataset : the test set the metrics are reported on
  n_train : approx training-set size (configurations)
  n_test  : approx test-set size (configurations)
  e_mae   : energy MAE (float or None) with e_unit
  f_mae   : force  MAE (float or None) with f_unit
  paper   : short citation (author year, arXiv id)
"""
from __future__ import annotations

LITERATURE_REFERENCES = [
    # ---- UMA (fairchem) — Wood et al. 2025, arXiv:2506.23971 ----
    {
        "model": "UMA-S-1", "family": "UMA",
        "dataset": "OMat24 (materials, val)",
        "n_train": "~100M+", "n_test": "~1M",
        "e_mae": 0.020, "e_unit": "eV/atom",
        "f_mae": 0.045, "f_unit": "eV/Å",
        "paper": "Wood et al. 2025 (arXiv:2506.23971)",
    },
    {
        "model": "UMA-S-1", "family": "UMA",
        "dataset": "OC20 S2EF (catalysis, test)",
        "n_train": "~100M+", "n_test": "~1M",
        "e_mae": None, "e_unit": "eV",
        "f_mae": 0.025, "f_unit": "eV/Å",
        "paper": "Wood et al. 2025 (arXiv:2506.23971)",
    },
    # ---- MACE foundation models ----
    {
        "model": "MACE-MP-0 (medium)", "family": "MACE",
        "dataset": "MPtrj (inorganic, held-out test)",
        "n_train": "~1.58M", "n_test": "~16k",
        "e_mae": 0.033, "e_unit": "eV/atom",
        "f_mae": 0.074, "f_unit": "eV/Å",
        "paper": "Batatia et al. 2024 (arXiv:2401.00096)",
    },
    {
        "model": "MACE-OFF23 (large)", "family": "MACE",
        "dataset": "SPICE (organic, test)",
        "n_train": "~1M", "n_test": "~?",
        "e_mae": 0.9, "e_unit": "kcal/mol",
        "f_mae": 1.8, "f_unit": "kcal/mol/Å",
        "paper": "Kovács et al. 2023 (arXiv:2312.15211)",
    },
]


def has_references() -> bool:
    return bool(LITERATURE_REFERENCES)
