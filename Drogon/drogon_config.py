from pathlib import Path
ROOT = Path(__file__).resolve().parent
MASTER = ROOT / 'data' / 'drogon_master_v01.npz'
REFERENCE = ROOT / 'data' / 'reference_history.npz'
GENERATED = ROOT / 'generated'
SEEDS = (2026, 42, 1000, 100, 10)
