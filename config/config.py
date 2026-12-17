"""Global configuration for the whole project.

Every threshold, window and rule of the frozen protocol lives here and nowhere else.
Any value may be overridden with an environment variable of the same name, prefixed
with NFL_, which is how the Kaggle notebook points the code at a different data folder.
"""
import os

# ----------------------------------------------------------------------------- paths
DATA_ROOT: str | None = os.environ.get("NFL_DATA_ROOT")
RESULTS_JSON: str = os.environ.get("NFL_RESULTS_JSON", "results/results.json")
RESULTS_TXT: str = os.environ.get("NFL_RESULTS_TXT", "results/results_report.txt")
EXPLORATORY_JSON: str = os.environ.get("NFL_EXPLORATORY_JSON", "results/exploratory.json")
FIGURES_DIR: str = os.environ.get("NFL_FIGURES_DIR", "results/figures")

# ----------------------------------------------------------------------------- reproducibility
RANDOM_SEED: int = 20261216
N_BOOTSTRAP: int = int(os.environ.get("NFL_N_BOOTSTRAP", "10000"))
ALPHA: float = 0.05

# ----------------------------------------------------------------------------- cohort
SEASONS: tuple[int, ...] = (2023, 2024, 2025)
POSITIONS: tuple[str, ...] = ("WR", "TE")
ROOKIE_SEASON: int = 1
MIN_ROUTES_H1: int = 20
MIN_PLAYS_H2: int = 30

# ----------------------------------------------------------------------------- measurement
FRAME_DT_S: float = 0.1
PEAK_WINDOW_S: float = 4.0
MIN_COMBINE_FRAMES: int = 20
MIN_ROUTE_FRAMES: int = 20
MAX_PLAUSIBLE_SPEED: float = 12.0
MAX_COMBINE_GAP_S: float = 1.0
GATES_YD: tuple[float, ...] = (10.0, 20.0, 30.0, 40.0)
TURN_WINDOW_FRAMES: int = 8
TURN_MIN_ARM_YD: float = 1.0

# ----------------------------------------------------------------------------- exclusions
EXCLUDED_GAME_IDS: tuple[int, ...] = (2023100108,)
SHORT_PASS_YARDS: float = 10.0
UNDRAFTED_PICK: float = 300.0

# ----------------------------------------------------------------------------- model
CUSHION_ADJUST: tuple[str, ...] = ("team_coverage_type", "lined_up_position", "down")
H1_CONTROLS: tuple[str, ...] = ("forty", "draft_pick", "undrafted")
H2_CONTROLS: tuple[str, ...] = ("forty", "draft_pick", "undrafted", "share_zone",
                                "share_slot", "mean_yards_to_go")

# ----------------------------------------------------------------------------- io
CHUNK_ROWS: int = 1_000_000
PROGRESS_EVERY_CHUNKS: int = 10
TRACKING_COLUMNS: tuple[str, ...] = ("game_id", "play_id", "nfl_id", "time", "x", "y", "s", "event")
TABLES: tuple[str, ...] = ("combine_results", "players", "games", "player_career_successes",
                           "player_play", "combine_tracking")
