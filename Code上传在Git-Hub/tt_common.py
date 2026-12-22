"""
tt_common.py
Shared settings and helper functions for the Group 2 behaviour-analysis notebooks
(MLIM7349/TDLL7349 Group 2 Final Report, Section 4.1 / RQ1: what learners do after an AI tutor reply).

Every notebook in this folder starts with:  from tt_common import *
Keep this file in the same folder as the notebooks.

Contents
  1. Paths (finds the TutorTrace dataset automatically)
  2. Study constants (deployments, event types, window lengths)
  3. Loading and cleaning raw telemetry
  4. Plot style and colours
  5. Statistics helpers (student-cluster bootstrap, within-student comparison, Mann-Whitney)
"""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent          # this folder
DATASET_NAME = "TutorTrace_dataset_and_benchmark-uist"

# If the dataset cannot be found automatically, write its full path here, e.g.
# DATA_ROOT_MANUAL = "/Users/<you>/Desktop/.../TutorTrace_dataset_and_benchmark-uist"
DATA_ROOT_MANUAL = None


def find_data_root():
    """Look for the TutorTrace folder next to, or a few levels above, this folder."""
    candidates = []
    if DATA_ROOT_MANUAL:
        candidates.append(Path(DATA_ROOT_MANUAL))
    if os.environ.get("TUTORTRACE_ROOT"):
        candidates.append(Path(os.environ["TUTORTRACE_ROOT"]))
    for up in (HERE, *list(HERE.parents)[:4]):
        candidates.append(up / DATASET_NAME)
    for c in candidates:
        if (c / "dataset" / "raw_telemetry").is_dir():
            return c
    raise FileNotFoundError(
        "TutorTrace dataset not found. Set DATA_ROOT_MANUAL at the top of tt_common.py "
        "to the folder that contains dataset/raw_telemetry.")


DATA_ROOT = find_data_root()
RAW_DIR = DATA_ROOT / "dataset" / "raw_telemetry"
LABEL_DIR = DATA_ROOT / "dataset" / "query_labels"

DATA_OUT = HERE / "data"      # derived tables (episodes.csv, students.csv)
TAB_DIR = HERE / "tables"     # result tables (csv)
FIG_DIR = HERE / "figures"    # figures (png)
for _d in (DATA_OUT, TAB_DIR, FIG_DIR):
    _d.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 2. Study constants
# ---------------------------------------------------------------------------
# (code, file, task, label file number or None)
DEPLOYMENTS = [
    ("D1", "deployment_1.json", "Playlist", 1),
    ("D2", "deployment_2.json", "Playlist", 2),
    ("D3", "deployment_3_baseline.json", "Grade Book", 3),
    ("D4", "deployment_4_intervention.json", "Grade Book", None),
]
DEPS = [d[0] for d in DEPLOYMENTS]
TASK = {d[0]: d[2] for d in DEPLOYMENTS}
# Comparison groups: easy task / hard task / hard task + intervention
GROUP = {"D1": "Playlist", "D2": "Playlist", "D3": "D3", "D4": "D4"}
GROUPS = ["Playlist", "D3", "D4"]

# Events that change the code (selecting or copying code is NOT an edit)
EDIT_EVENTS = {"CODE_TYPE", "CODE_DELETE", "CODE_PASTE", "CODE_DELETE_SELECTION", "CODE_CUT",
               "CODE_UNDO", "CODE_REDO", "CODE_INDENT", "CODE_UNKNOWN"}
RUN_EVENT = "TERMINAL_RUN"          # the student clicked "Run Tests"
QUERY_EVENT = "CHAT_QUERY"          # the student sent a message to the AI tutor
REPLY_EVENT = "CHAT_RESPONSE"       # the AI tutor's reply arrived
TEST_EVENT = "TEST_CASE_RESULT"     # test results (used to find task completion)
TAB_EVENT = "TAB_STATE"             # browser tab became hidden / visible

MAIN_WINDOW_S = 60                  # main observation window after each reply
WINDOWS_S = (30, 60, 90)            # windows used in the sensitivity check
OFFSCREEN_SPAN_S = 90               # off-screen time is measured in the first 90 s ...
OFFSCREEN_LIMIT_S = 30              # ... and an episode is flagged if it exceeds 30 s (paper convention)

ACTIONS = ["edit", "run", "requery", "none"]
ACTION_LABEL = {"edit": "Edit code", "run": "Run code", "requery": "Re-ask AI", "none": "No action"}

# ---------------------------------------------------------------------------
# 3. Loading and cleaning raw telemetry
# ---------------------------------------------------------------------------
def load_raw(fname):
    """Return {student_id: list_of_events} for one deployment file.

    D1-D3 are stored as {student_id: {"student_name", "event_count", "events"}};
    D4 uses a wrapped format {"students": [{"student_id", "name", "event_count", "events"}]}.
    Name fields are dropped here and never used anywhere in the analysis.
    """
    with open(RAW_DIR / fname, encoding="utf-8") as fh:
        d = json.load(fh)
    if "students" in d:
        return {str(s["student_id"]): s["events"] for s in d["students"]}
    return {str(k): v["events"] for k, v in d.items()}


def event_key(e):
    """Identity of an event: timestamp + type + payload. Two events with the same key are exact duplicates."""
    return (e["timestamp"], e["type"], json.dumps(e.get("payload", {}), sort_keys=True))


def clean_events(events):
    """Sort events by timestamp (stable) and drop exact duplicates."""
    out, seen = [], set()
    for e in sorted(events, key=lambda x: x["timestamp"]):
        k = event_key(e)
        if k in seen:
            continue
        seen.add(k)
        out.append(e)
    return out


def completion_time(events):
    """Timestamp (ms) of the first test result in which every test passed; None if never completed."""
    for e in events:
        if e["type"] == TEST_EVENT:
            p = e.get("payload", {})
            total, passed = int(p.get("total_tests", 0) or 0), int(p.get("passed_count", 0) or 0)
            if total > 0 and passed == total:
                return e["timestamp"]
    return None


def load_labels(num):
    """Guided / dependent labels, indexed by (student_id, query_index). num = 1, 2 or 3."""
    lab = pd.read_csv(LABEL_DIR / f"deployment_{num}_labels.csv", dtype={"student_id": str})
    return lab.set_index(["student_id", "query_index"])["query_type"]

# ---------------------------------------------------------------------------
# 4. Plot style and colours
# ---------------------------------------------------------------------------
# One colour rule for every figure, chosen so that it stays readable with red-green colour
# blindness: no red and no green anywhere.
#   Hue = WHAT the student did:   edit = blue, run = sky blue, re-ask / passive re-query = orange,
#                                 no action / task completion = grey
#   Lightness = WHICH group:      Playlist (D1, D2) = light, D3 = medium, D4 (intervention) = dark
BASE = {"edit": "#0072B2", "run": "#56B4E9", "requery": "#E69F00", "none": "#7F7F7F"}


def _mix(hex_color, other, w):
    a = np.array(mpl.colors.to_rgb(hex_color))
    b = np.array(mpl.colors.to_rgb(other))
    return mpl.colors.to_hex((1 - w) * a + w * b)


def shade(action, level):
    """Colour of an action ('edit', 'run', 'requery', 'none') at a lightness level ('light', 'mid', 'dark', 'base')."""
    if action == "none":
        return {"light": "#C8C8C8", "mid": "#8C8C8C", "dark": "#262626", "base": "#7F7F7F"}[level]
    b = BASE[action]
    return {"light": _mix(b, "white", 0.55), "mid": _mix(b, "white", 0.22),
            "dark": _mix(b, "black", 0.28), "base": b}[level]


LEVEL = {"D1": "light", "D2": "light", "Playlist": "light", "D3": "mid", "D1–D3": "mid", "D4": "dark"}


def group_color(group, action="none"):
    """Colour of a group for a given action: same hue as the action, lightness set by the group."""
    return shade(action, LEVEL[group])


COL_ACTION = {"edit": BASE["edit"], "run": BASE["run"], "requery": BASE["requery"], "none": "#C8C8C8"}  # bars, lines
TEXT_ACTION = {"edit": BASE["edit"], "run": shade("run", "dark"), "requery": shade("requery", "dark"),
               "none": "#555555"}                                                                     # text on white
COL_GROUP = {g: group_color(g) for g in ("Playlist", "D3", "D4", "D1–D3")}   # neutral, for legends
COL_DEP = {d: group_color(d) for d in DEPS}
INK, MUTED, GRID = "#1A1A1A", "#6B6B6B", "#E4E4E4"
WINDOW_FILL = "#E8EEF5"    # the 60-s observation window
WINDOW_TEXT = "#4F6378"
SHADE_FILL = "#F0F0F0"     # any other shaded span (e.g. the first 30 s)

FIG_WIDTH = 6.3   # inches: the text width of an A4 page with 2.5 cm margins

# Text sizes in pt at the printed width (smallest text in any figure: 9 pt)
FS_TITLE = 10    # panel titles (bold)
FS_LABEL = 10    # axis labels
FS_TEXT = 9.5    # labels written inside the plot
FS_SMALL = 9     # tick labels, legends, value labels: the smallest text in any figure


def set_style():
    """One style for every figure: text from FS_SMALL (9 pt) to FS_TITLE (10 pt) at the printed width of 6.3 in."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": FS_TEXT, "axes.titlesize": FS_TITLE, "axes.labelsize": FS_LABEL,
        "legend.fontsize": FS_SMALL, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
        "axes.edgecolor": "#9A9A9A", "axes.labelcolor": INK, "axes.linewidth": 0.8,
        "xtick.color": "#4A4A4A", "ytick.color": "#4A4A4A",
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save_fig(fig, name):
    """Save a figure as PNG into figures/ and return the path."""
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    return path


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"

# ---------------------------------------------------------------------------
# 5. Statistics helpers
# ---------------------------------------------------------------------------
def cluster_boot_share(df, col, cluster="uid", n_boot=4000, seed=7349):
    """95% CI for a pooled share (mean of a 0/1 column) when episodes are nested in students.

    Whole students are resampled with replacement, so the interval reflects that
    episodes from the same student are not independent.
    Returns (share, ci_low, ci_high, boot_draws).
    """
    g = df.groupby(cluster)[col].agg(["sum", "size"])
    num, den = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    draws = num[idx].sum(1) / den[idx].sum(1)
    return num.sum() / den.sum(), *np.percentile(draws, [2.5, 97.5]), draws


def cluster_boot_diff(df_a, df_b, col, cluster="uid", n_boot=4000, seed=7349):
    """Difference in pooled shares (b minus a) between two independent groups of students, with 95% CI."""
    sa, *_, da = cluster_boot_share(df_a, col, cluster, n_boot, seed)
    sb, *_, db = cluster_boot_share(df_b, col, cluster, n_boot, seed + 1)
    d = db - da
    return sb - sa, *np.percentile(d, [2.5, 97.5])


def within_student_diff(E, factor, lv0, lv1, outcome, n_boot=5000, seed=0):
    """Compare two kinds of episodes inside the same students (each student is their own control).

    For every student who has episodes at both levels, take the student's mean outcome at each
    level, then the difference (lv1 - lv0) in percentage points. Returns the mean difference,
    a bootstrap 95% CI over students, the Wilcoxon signed-rank p-value and the number of students.
    """
    P = (E[E[factor].isin([lv0, lv1])]
         .groupby(["uid", factor])[outcome].mean().unstack(factor).dropna())
    d = (P[lv1] - P[lv0]).to_numpy() * 100
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, (n_boot, len(d))).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try:
        p = stats.wilcoxon(P[lv1], P[lv0]).pvalue
    except ValueError:
        p = np.nan
    return dict(n_students=len(P), diff_pp=d.mean(), ci_low=lo, ci_high=hi, wilcoxon_p=p)


def mann_whitney(a, b):
    """Two-sided Mann-Whitney U test with the rank-biserial correlation (r > 0: b tends to be larger)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    res = stats.mannwhitneyu(b, a, alternative="two-sided")
    r = 2 * res.statistic / (len(a) * len(b)) - 1
    return dict(n_a=len(a), n_b=len(b), U=res.statistic, p=res.pvalue, r_rank_biserial=r)


def fmt_p(p):
    if pd.isna(p):
        return "n/a"
    return "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0")


print(f"tt_common loaded. Dataset found: {DATA_ROOT.name}. Outputs go to data/, tables/, figures/ in this folder.")
