"""Paths and constants shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "openf1"          # raw OpenF1 pull
DATA_CLEAN = ROOT / "data" / "clean"         # cleaned tables
OUTPUTS = ROOT / "outputs"                   # predictions JSON + results summary

SEED = 42
TEST_START = 25          # first race_order of the walk-forward test window (2025 Australian GP)
PACE_START = 6           # the pace model is walk-forwarded from here, so Model 1 can train on it
HL_FORM = 6.0            # half-life (races) of the rolling form features

SLICKS = ["SOFT", "MEDIUM", "HARD"]
COMP_CODE = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
COMP_LETTER = {"SOFT": "S", "MEDIUM": "M", "HARD": "H"}

# Hand-built track attribute (not derived from outcomes). Kuala Lumpur 2026 has no history.
STREET = {"Jeddah", "Melbourne", "Miami", "Monte Carlo", "Montreal", "Baku", "Singapore", "Las Vegas", "Madring"}
TEAM_ALIAS = {"RB": "Racing Bulls", "Kick Sauber": "Audi"}     # renames, so team form carries over
