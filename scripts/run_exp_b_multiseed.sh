#!/usr/bin/env bash
# ==============================================================================
# run_exp_b_multiseed.sh
# ──────────────────────
# Multi-seed Experiment B experiment: N independent training runs of the
# learnable state-dependent single discount γ_φ(s), each evaluated on S1..S5,
# then aggregated.
#
# Experiment B is parameterised by the two bounds of the learnable discount:
#   - gamma_0         : γ_max, the long-horizon discount (fixed at 0.99 in the
#                       paper, the same value the learned γ is anchored to),
#   - gamma_s_danger  : γ_min, the danger horizon floor reached at peak
#                       conflict (default 0.0, as in the Exp B specification).
# The learned discount γ within a run varies in [gamma_s_danger, gamma_0].
#
# For each run i (training seed = SEED + i):
#   1. Train Experiment B (mode=exp_b, learnable γ_φ(s), single critic).
#   2. Evaluate the final checkpoint across scenarios, writing per-run
#      results into <out>/run_<i>/ (evaluation_summary.json, eval_scenario_*.csv).
#   3. Record the run state in <out>/progress.json.
# After all N runs:
#   4. Average the N runs, writing mean/std statistics into
#        <out>/summary_stats.json  (per scenario + overall, with values)
#        <out>/summary_table.txt   (human-readable tables)
#
# Resumable at any point: progress lives in <out>/progress.json.
#   - runs already evaluated are skipped,
#   - runs that finished training are only re-evaluated,
#   - runs interrupted mid-training are retrained (partial checkpoint removed),
# so re-running the same command never starts over. Ctrl+C is safe.
#
# Layout:
#   output/exp_b_multiseed_g0_<g0>_gsd_<gsd>/run_00/...   <- per-run eval results
#   output/exp_b_multiseed_g0_<g0>_gsd_<gsd>/progress.json
#   output/exp_b_multiseed_g0_<g0>_gsd_<gsd>/summary_stats.json
#   output/exp_b_multiseed_g0_<g0>_gsd_<gsd>/summary_table.txt
#   checkpoints/mo_sd/exp_b_multiseed_g0_<g0>_gsd_<gsd>/run_00/final_model.zip
#
# Usage:
#   bash scripts/run_exp_b_multiseed.sh --gamma_0 0.99 --gamma_s_danger 0.0 --n_runs 5
#   bash scripts/run_exp_b_multiseed.sh -g 0.99 --gsd 0.80 -n 3
#   bash scripts/run_exp_b_multiseed.sh 0.99 5            # gamma_0=0.99, N=5, gsd=0.0
#   TIMESTEPS=200000 N_SIMS=100 bash scripts/run_exp_b_multiseed.sh 0.99 0.8 3
#
#   Positional form: <gamma_0> <n_runs>, or <gamma_0> <gamma_s_danger> <n_runs>.
#
# Env overrides:
#   TIMESTEPS=800000 NUM_WORKERS=24 LEARNING_RATE=3e-4 GAP_PENALTY_WEIGHT=0.25
#   N_SIMS=200 SCENARIOS="S1 S2 S3 S4 S5" SEED=42 (run 0 train seed)
#   EVAL_SEED=42 RECORD_EPISODES=0 OUT_DIR CKPT_ROOT
#
# Note: all N runs are evaluated with the same EVAL_SEED, so the across-run
# spread reflects policy (training-seed) variance, not evaluation noise.
# ==============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT_ROOT="$(pwd)"

export PYTHONPATH="${PROJECT_ROOT}:/home/rgb/flow:${PYTHONPATH:-}"

# Pick Python environment (same preference order as the other scripts)
if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
    PYTHON_CMD="${CONDA_PREFIX}/bin/python"
elif [ -x "/home/cse/miniconda3/envs/flow/bin/python" ]; then
    PYTHON_CMD="/home/cse/miniconda3/envs/flow/bin/python"
elif [ -x "/home/rgb/miniconda3/envs/flow/bin/python" ]; then
    PYTHON_CMD="/home/rgb/miniconda3/envs/flow/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="python3"
else
    PYTHON_CMD="python"
fi

usage() {
    cat <<'EOF'
Usage: bash scripts/run_exp_b_multiseed.sh --gamma_0 <gamma_0> --n_runs <N>
                                           [--gamma_s_danger <gamma_min>]
       bash scripts/run_exp_b_multiseed.sh <gamma_0> <N>
       bash scripts/run_exp_b_multiseed.sh <gamma_0> <gamma_s_danger> <N>

Trains N Experiment B agents (learnable state-dependent single discount
γ_φ(s), one training seed each), evaluates each on scenarios S1..S5, then
averages the N runs into a mean/std summary. The learned discount is bounded
in [gamma_s_danger, gamma_0]. Progress is tracked in <out>/progress.json, so
the command can be interrupted and re-run to resume without starting over.

Options:
  -g, --gamma_0 GAMMA_0        Upper discount bound γ_max in (0, 1). Required.
      --gsd, --gamma_s_danger  Danger horizon floor γ_min in [0, gamma_0).
                               Default: 0.0.
  -n, --n_runs N               Number of independent training runs. Required.
      --port PORT              SUMO base port (default: a free port per simulation).
  -h, --help                   Show this help.

Positional form: two values mean <gamma_0> <N> (γ_min defaults to 0.0); three
values mean <gamma_0> <gamma_s_danger> <N>.

Environment overrides: TIMESTEPS, NUM_WORKERS, LEARNING_RATE,
GAP_PENALTY_WEIGHT, N_SIMS, SCENARIOS, SEED, EVAL_SEED, RECORD_EPISODES,
OUT_DIR, CKPT_ROOT, SUMO_PORT.
EOF
}

GAMMA_0=""
GSD=""
N_RUNS=""
PORT_ARG=""
POSITIONAL=()
while [ $# -gt 0 ]; do
    case "$1" in
        -g|--gamma|--gamma_0)
            [ $# -ge 2 ] || { echo "ERROR: $1 requires a value." >&2; exit 2; }
            GAMMA_0="$2"
            shift 2
            ;;
        --gamma=*|--gamma_0=*)
            GAMMA_0="${1#*=}"
            shift
            ;;
        --gsd|--gamma_s_danger)
            [ $# -ge 2 ] || { echo "ERROR: $1 requires a value." >&2; exit 2; }
            GSD="$2"
            shift 2
            ;;
        --gsd=*|--gamma_s_danger=*)
            GSD="${1#*=}"
            shift
            ;;
        -n|--n-runs|--n_runs)
            [ $# -ge 2 ] || { echo "ERROR: $1 requires a value." >&2; exit 2; }
            N_RUNS="$2"
            shift 2
            ;;
        --n-runs=*|--n_runs=*)
            N_RUNS="${1#*=}"
            shift
            ;;
        --port)
            [ $# -ge 2 ] || { echo "ERROR: $1 requires a value." >&2; exit 2; }
            PORT_ARG="$2"
            shift 2
            ;;
        --port=*)
            PORT_ARG="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "ERROR: unknown option '$1'." >&2
            usage >&2
            exit 2
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

# Positional form: <gamma_0> <N> or <gamma_0> <gamma_s_danger> <N>
if [ ${#POSITIONAL[@]} -eq 2 ]; then
    [ -z "$GAMMA_0" ] && GAMMA_0="${POSITIONAL[0]}"
    [ -z "$N_RUNS" ] && N_RUNS="${POSITIONAL[1]}"
elif [ ${#POSITIONAL[@]} -eq 3 ]; then
    [ -z "$GAMMA_0" ] && GAMMA_0="${POSITIONAL[0]}"
    [ -z "$GSD" ] && GSD="${POSITIONAL[1]}"
    [ -z "$N_RUNS" ] && N_RUNS="${POSITIONAL[2]}"
elif [ ${#POSITIONAL[@]} -ne 0 ]; then
    echo "ERROR: expected 2 or 3 positional arguments; got ${#POSITIONAL[@]}." >&2
    usage >&2
    exit 2
fi

GSD="${GSD:-0.0}"

if [ -z "$GAMMA_0" ] || [ -z "$N_RUNS" ]; then
    echo "ERROR: both --gamma_0 and --n_runs are required." >&2
    usage >&2
    exit 2
fi

if ! "$PYTHON_CMD" -c 'import sys; g = float(sys.argv[1]); raise SystemExit(0 if 0.0 < g < 1.0 else 1)' "$GAMMA_0" 2>/dev/null; then
    echo "ERROR: --gamma_0 must be a number in (0, 1); got '${GAMMA_0}'." >&2
    exit 2
fi

if ! "$PYTHON_CMD" -c 'import sys; g = float(sys.argv[1]); raise SystemExit(0 if 0.0 <= g < 1.0 else 1)' "$GSD" 2>/dev/null; then
    echo "ERROR: --gamma_s_danger must be a number in [0, 1); got '${GSD}'." >&2
    exit 2
fi

if ! "$PYTHON_CMD" -c 'import sys; g0, gsd = float(sys.argv[1]), float(sys.argv[2]); raise SystemExit(0 if gsd < g0 else 1)' "$GAMMA_0" "$GSD" 2>/dev/null; then
    echo "ERROR: --gamma_s_danger must be strictly below --gamma_0 (the learned discount is bounded in [gamma_s_danger, gamma_0]); got gamma_s_danger=${GSD}, gamma_0=${GAMMA_0}." >&2
    exit 2
fi

case "$N_RUNS" in
    ''|*[!0-9]*)
        echo "ERROR: --n_runs must be a positive integer; got '${N_RUNS}'." >&2
        exit 2
        ;;
esac
if [ "$N_RUNS" -lt 1 ]; then
    echo "ERROR: --n_runs must be at least 1; got '${N_RUNS}'." >&2
    exit 2
fi

# Experiment configuration (override via environment)
TIMESTEPS=${TIMESTEPS:-800000}
NUM_WORKERS=${NUM_WORKERS:-24}
LEARNING_RATE=${LEARNING_RATE:-3e-4}
GAP_PENALTY_WEIGHT=${GAP_PENALTY_WEIGHT:-0.25}
N_SIMS=${N_SIMS:-200}
SCENARIOS=${SCENARIOS:-"S1 S2 S3 S4 S5"}
BASE_SEED=${SEED:-42}
EVAL_SEED=${EVAL_SEED:-42}
# SUMO base port (default: a free port per simulation)
PORT="${PORT_ARG:-${SUMO_PORT:-}}"
PORT_FLAG=""
if [ -n "${PORT}" ]; then
    PORT_FLAG="--port ${PORT}"
fi

TAG="exp_b_multiseed_g0_${GAMMA_0}_gsd_${GSD}"
OUT_DIR=${OUT_DIR:-"output/${TAG}"}
CKPT_ROOT=${CKPT_ROOT:-"checkpoints/mo_sd/${TAG}"}
PROGRESS_FILE="${OUT_DIR}/progress.json"

mkdir -p "$OUT_DIR"

RECORD_FLAG=""
if [ "${RECORD_EPISODES:-0}" = "1" ]; then
    RECORD_FLAG="--record_episodes"
else
    RECORD_FLAG="--no_record_episodes"
fi

# --- Resumable progress tracking (<out>/progress.json) ------------------------
# state_init preserves entries from a previous (possibly interrupted) invocation
# and only fills in missing runs as "pending".
state_init() {
    "$PYTHON_CMD" - "$PROGRESS_FILE" "$GAMMA_0" "$GSD" "$N_RUNS" "$BASE_SEED" "$EVAL_SEED" "$TIMESTEPS" <<'PY'
import json
import os
import sys
from datetime import datetime

path, gamma_0, gsd, n_runs, base_seed, eval_seed, timesteps = sys.argv[1:8]
now = datetime.now().isoformat(timespec="seconds")

try:
    with open(path) as f:
        state = json.load(f)
except (OSError, ValueError):
    state = {}

state.update({
    "mode": "exp_b",
    "gamma_0": float(gamma_0),
    "gamma_s_danger": float(gsd),
    "n_runs": int(n_runs),
    "base_seed": int(base_seed),
    "eval_seed": int(eval_seed),
    "timesteps": int(timesteps),
    "updated_at": now,
})
state.setdefault("created_at", now)

runs = state.setdefault("runs", {})
for i in range(int(n_runs)):
    entry = runs.setdefault(str(i), {})
    entry.setdefault("seed", int(base_seed) + i)
    entry.setdefault("status", "pending")

tmp = path + ".tmp"
with open(tmp, "w") as f:
    json.dump(state, f, indent=2, sort_keys=True)
    f.write("\n")
os.replace(tmp, path)
PY
}

# state_get <run_index> -> prints the recorded status ("" if unknown)
state_get() {
    "$PYTHON_CMD" - "$PROGRESS_FILE" "$1" <<'PY'
import json
import sys

path, idx = sys.argv[1], sys.argv[2]
try:
    with open(path) as f:
        state = json.load(f)
except (OSError, ValueError):
    print("")
    raise SystemExit(0)
print(state.get("runs", {}).get(idx, {}).get("status", ""))
PY
}

# state_set <run_index> <status> <seed> <checkpoint> <eval_dir>
state_set() {
    "$PYTHON_CMD" - "$PROGRESS_FILE" "$@" <<'PY'
import json
import os
import sys
from datetime import datetime

path, idx, status, seed, ckpt, run_dir = sys.argv[1:7]
now = datetime.now().isoformat(timespec="seconds")

try:
    with open(path) as f:
        state = json.load(f)
except (OSError, ValueError):
    state = {}

runs = state.setdefault("runs", {})
entry = runs.setdefault(idx, {})
entry.update({
    "seed": int(seed),
    "status": status,
    "checkpoint": ckpt,
    "eval_dir": run_dir,
    "updated_at": now,
})
if status == "training":
    entry["started_at"] = now
elif status == "evaluated":
    entry["finished_at"] = now
state["updated_at"] = now

tmp = path + ".tmp"
with open(tmp, "w") as f:
    json.dump(state, f, indent=2, sort_keys=True)
    f.write("\n")
os.replace(tmp, path)
PY
}

on_interrupt() {
    echo ""
    echo "Interrupted. Progress is recorded in: ${PROGRESS_FILE}"
    echo "Resume without starting over with the same command:"
    echo "  bash scripts/run_exp_b_multiseed.sh --gamma_0 ${GAMMA_0} --gamma_s_danger ${GSD} --n_runs ${N_RUNS}"
    exit 130
}
trap on_interrupt INT TERM

state_init

echo "================================================================================"
echo " MD-AIM Experiment B multi-seed runs (learnable single discount γ_φ(s))"
echo " Python       : ${PYTHON_CMD}"
echo " gamma_0      : ${GAMMA_0}  (γ_max)"
echo " gamma_s_danger: ${GSD}  (γ_min)"
echo " Runs (N)     : ${N_RUNS} (train seeds ${BASE_SEED}..$((BASE_SEED + N_RUNS - 1)))"
echo " Timesteps    : ${TIMESTEPS} per run | workers: ${NUM_WORKERS} | lr: ${LEARNING_RATE}"
echo " Eval         : n_sims=${N_SIMS} | scenarios=${SCENARIOS} | eval seed=${EVAL_SEED}"
echo " Output       : ${OUT_DIR}"
echo " Checkpoints  : ${CKPT_ROOT}"
echo " Progress     : ${PROGRESS_FILE}"
echo "================================================================================"

# --- Train + evaluate each of the N runs --------------------------------------
for i in $(seq 0 $((N_RUNS - 1))); do
    RUN_TAG=$(printf "run_%02d" "$i")
    RUN_SEED=$((BASE_SEED + i))
    RUN_DIR="${OUT_DIR}/${RUN_TAG}"
    CKPT_DIR="${CKPT_ROOT}/${RUN_TAG}"
    CKPT_FILE="${CKPT_DIR}/final_model.zip"
    SUMMARY_JSON="${RUN_DIR}/evaluation_summary.json"

    mkdir -p "$RUN_DIR" "$CKPT_DIR"

    status=$(state_get "$i")

    echo ""
    echo "--------------------------------------------------------------------------------"
    echo " [Run $((i + 1))/${N_RUNS}] ${RUN_TAG} | gamma_0=${GAMMA_0} | gamma_s_danger=${GSD} | train seed=${RUN_SEED} | state=${status:-pending}"
    echo "   checkpoint : ${CKPT_DIR}"
    echo "   results    : ${RUN_DIR}"
    echo "--------------------------------------------------------------------------------"

    if [ "$status" = "evaluated" ] && [ -f "$SUMMARY_JSON" ]; then
        echo "  [SKIP] already trained and evaluated."
        continue
    fi

    need_train=1
    if { [ "$status" = "trained" ] || [ "$status" = "evaluated" ]; } && [ -f "$CKPT_FILE" ]; then
        need_train=0
        echo "  [RESUME] checkpoint found; skipping training, re-evaluating."
    fi

    # --- 1. Train -------------------------------------------------------------
    if [ "$need_train" = "1" ]; then
        # A previous attempt may have been killed mid-training; SB3 saves a
        # partial model in its finally block, so drop it and train cleanly.
        rm -f "$CKPT_FILE"
        state_set "$i" "training" "$RUN_SEED" "$CKPT_FILE" "$RUN_DIR"

        echo "  Training ${TIMESTEPS} timesteps..."
        "$PYTHON_CMD" src/configs/train_mo_sd.py \
            --mode exp_b \
            --gamma_0 "$GAMMA_0" \
            --gamma_s_danger "$GSD" \
            --timesteps "$TIMESTEPS" \
            --num_workers "$NUM_WORKERS" \
            --learning_rate "$LEARNING_RATE" \
            --seed "$RUN_SEED" \
            --gap_penalty_weight "$GAP_PENALTY_WEIGHT" \
            --checkpoint_dir "$CKPT_DIR" \
            ${PORT_FLAG} \
            --note "exp_b_multiseed g0=${GAMMA_0} gsd=${GSD} run=${RUN_TAG} seed=${RUN_SEED} steps=${TIMESTEPS}"

        if [ ! -f "$CKPT_FILE" ]; then
            echo "ERROR: training finished but ${CKPT_FILE} is missing." >&2
            exit 1
        fi
        state_set "$i" "trained" "$RUN_SEED" "$CKPT_FILE" "$RUN_DIR"
    fi

    # --- 2. Evaluate ----------------------------------------------------------
    echo "  Evaluating on scenarios: ${SCENARIOS} (n_sims=${N_SIMS}, seed=${EVAL_SEED})..."
    "$PYTHON_CMD" src/eval/evaluate_mo_sd.py \
        --checkpoint "$CKPT_FILE" \
        --scenarios ${SCENARIOS} \
        --n_sims "$N_SIMS" \
        --seed "$EVAL_SEED" \
        --output_dir "$RUN_DIR" \
        ${RECORD_FLAG} \
        ${PORT_FLAG}

    if [ ! -f "$SUMMARY_JSON" ]; then
        echo "ERROR: evaluation finished but ${SUMMARY_JSON} is missing." >&2
        exit 1
    fi
    state_set "$i" "evaluated" "$RUN_SEED" "$CKPT_FILE" "$RUN_DIR"
    echo "  [DONE] results saved to ${RUN_DIR}/"
done

# --- 3. Aggregate the N runs into mean/std statistics ------------------------
echo ""
echo ">>> Aggregating ${N_RUNS} runs (mean/std across training seeds)..."

"$PYTHON_CMD" - "$OUT_DIR" "$GAMMA_0" "$GSD" "$N_RUNS" <<'PY'
import glob
import json
import os
import sys
from datetime import datetime

out_dir, gamma_0, gsd, n_requested = (
    sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]),
)


def mean(vals):
    return sum(vals) / len(vals)


def std(vals):
    """Sample standard deviation (ddof=1); 0.0 for a single value."""
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


EXCLUDE = {"seed", "runs_count"}

run_names, summaries = [], []
for path in sorted(glob.glob(os.path.join(out_dir, "run_*", "evaluation_summary.json"))):
    run = os.path.basename(os.path.dirname(path))
    try:
        with open(path) as f:
            summaries.append(json.load(f))
    except (OSError, ValueError) as exc:
        print(f"[summary] skipping unreadable {path}: {exc}", file=sys.stderr)
        continue
    run_names.append(run)

if not summaries:
    raise SystemExit(
        f"[summary] no run_*/evaluation_summary.json found in {out_dir}; nothing to aggregate."
    )

scenario_ids = sorted({s for summ in summaries for s in summ})
metric_keys = sorted({
    k
    for summ in summaries
    for s in summ.values()
    for k, v in s.items()
    if k not in EXCLUDE and isinstance(v, (int, float)) and not isinstance(v, bool)
})

# Per-scenario mean/std across the N runs
per_scenario = {}
for scen in scenario_ids:
    per_scenario[scen] = {}
    for m in metric_keys:
        vals = [float(summ[scen][m]) for summ in summaries if scen in summ and m in summ[scen]]
        if vals:
            per_scenario[scen][m] = {
                "mean": mean(vals),
                "std": std(vals),
                "n": len(vals),
                "values": vals,
            }

# Per-run overall value (average across its scenarios), then mean/std across runs
run_overall = []
for run, summ in zip(run_names, summaries):
    agg = {}
    for m in metric_keys:
        vals = [float(summ[s][m]) for s in summ if m in summ[s]]
        if vals:
            agg[m] = mean(vals)
    run_overall.append((run, agg))

overall = {}
for m in metric_keys:
    vals = [agg[m] for _, agg in run_overall if m in agg]
    if vals:
        overall[m] = {
            "mean": mean(vals),
            "std": std(vals),
            "n": len(vals),
            "values": vals,
        }

# Map each run back to its training seed recorded in progress.json
training_seeds = {}
try:
    with open(os.path.join(out_dir, "progress.json")) as f:
        progress = json.load(f)
    for idx, entry in progress.get("runs", {}).items():
        try:
            training_seeds[f"run_{int(idx):02d}"] = entry.get("seed")
        except (TypeError, ValueError):
            continue
except (OSError, ValueError, TypeError):
    pass

summary = {
    "mode": "exp_b",
    "gamma_0": gamma_0,
    "gamma_s_danger": gsd,
    "n_runs_requested": n_requested,
    "n_runs_evaluated": len(summaries),
    "evaluated_runs": run_names,
    "scenarios": scenario_ids,
    "metrics": metric_keys,
    "per_scenario": per_scenario,
    "overall": overall,
    "runs": [
        {
            "run": run,
            "training_seed": training_seeds.get(run),
            "overall": agg,
        }
        for run, agg in run_overall
    ],
    "generated_at": datetime.now().isoformat(timespec="seconds"),
}

json_path = os.path.join(out_dir, "summary_stats.json")
with open(json_path, "w") as f:
    json.dump(summary, f, indent=2)
    f.write("\n")


def table(title, stats_map):
    header = f"{'metric':30s}{'mean':>12s}{'std':>12s}{'n':>5s}"
    lines = [title, header, "-" * len(header)]
    for m in metric_keys:
        s = stats_map.get(m)
        if s:
            lines.append(f"{m:30s}{s['mean']:12.4f}{s['std']:12.4f}{s['n']:5d}")
    lines.append("")
    return lines


lines = [
    "MD-AIM Experiment B multi-seed summary (learnable single discount γ_φ(s))",
    f"gamma_0        : {gamma_0:g}",
    f"gamma_s_danger : {gsd:g}",
    f"runs           : {len(summaries)}/{n_requested} evaluated",
    f"scenarios      : {', '.join(scenario_ids)}",
    "",
]
lines += table("Overall (per-run scenario average, then mean/std across runs)", overall)
for scen in scenario_ids:
    lines += table(f"Scenario {scen}", per_scenario[scen])

table_path = os.path.join(out_dir, "summary_table.txt")
with open(table_path, "w") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
print(f"Summary stats written -> {json_path}")
print(f"Summary table written -> {table_path}")
PY

echo ""
echo "================================================================================"
echo " Experiment B multi-seed summary complete"
echo "   gamma_0        : ${GAMMA_0}"
echo "   gamma_s_danger : ${GSD}"
echo "   runs           : ${N_RUNS}"
echo "   results        : ${OUT_DIR}/run_*/evaluation_summary.json"
echo "   summary        : ${OUT_DIR}/summary_stats.json"
echo "                    ${OUT_DIR}/summary_table.txt"
echo "================================================================================"
