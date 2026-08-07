"""TEAM 22 multi-objective example."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.indicators.distance_indicator import derive_ideal_and_nadir_from_pf
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.indicators.spacing import SpacingIndicator
from pymoo.optimize import minimize

from flexopt import Evaluator, NamedArray, Solutions, build
from flexopt.config import load_problem

from team22_utils import eval_fg  # type: ignore[no-redef]

CONFIG_PATH = Path(__file__).with_name("team22_pybisol_8vars_2obj_mooc.json")
N_RUNS = 5
POP_SIZE = 40
N_GEN = 100
SEED = 42
VERBOSE = True
SAVE_HISTORY = True
SAVE_RESULTS = False
RESULTS_DIR = Path(__file__).with_name("team22_results")

# -----------------------------------------------------------------
problem = build(load_problem(CONFIG_PATH), "pymoo")
core_problem = problem.problem

input_names = list(core_problem.inputs.values_by("name"))
output_names = list(core_problem.outputs.values_by("name"))
var_names = [f"x_{var}" for var in  core_problem.variables.values_by("name")]
obj_names = [f"f_{obj}" for obj in core_problem.objectives.values_by("name")]
ineq_names = [f"g_{constr}" for constr in core_problem.ineq_constraints.values_by("name")]
eq_names = [f"h_{constr}" for constr in core_problem.eq_constraints.values_by("name")]

def pareto_mask(values: np.ndarray) -> np.ndarray:
    """Return the non-dominated mask for a minimization problem."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.zeros((0,), dtype=bool)

    mask = np.ones(values.shape[0], dtype=bool)
    for i, point in enumerate(values):
        if not mask[i]:
            continue
        current = values[mask]
        dominated = np.all(current >= point, axis=1) & np.any(current > point, axis=1)
        mask[np.where(mask)[0][dominated]] = False
        mask[i] = True
    return mask


def make_dataframe(pop) -> pd.DataFrame:

    variables = NamedArray(columns=core_problem.variables, values=pop.get('X'))
    inputs = Evaluator(core_problem).build_full_inputs(variables).values

    # TODO: Save outputs in solver
    evaluated = Evaluator(core_problem).evaluate(Solutions(variables=variables))
    outputs = evaluated.outputs.values

    return pd.concat(
        [
            pd.DataFrame(inputs, columns=input_names),
            pd.DataFrame(outputs, columns=output_names),
            pd.DataFrame(pop.get('X'), columns=var_names),
            pd.DataFrame(pop.get('F'), columns=obj_names),
            pd.DataFrame(pop.get('G'), columns=ineq_names),
            pd.DataFrame(pop.get('H'), columns=eq_names),
            pd.DataFrame(pop.get('CV').reshape(-1, 1), columns=['CV'])
        ],
        axis=1,
    )


rng = np.random.default_rng(SEED)
run_seeds = rng.integers(0, 1_000_000, size=N_RUNS)
run_palette = {i_run: color for i_run, color in enumerate(sns.color_palette("tab20", N_RUNS))}

final_rows: list[pd.DataFrame] = []
history_rows: list[pd.DataFrame] = []

for i_run, seed_run in enumerate(run_seeds):
    result = minimize(
        problem,
        NSGA2(pop_size=POP_SIZE),
        ("n_gen", N_GEN),
        seed=int(seed_run),
        verbose=VERBOSE,
        save_history=SAVE_HISTORY,
    )

    # F_check, G_check = eval_fg(problem, result.X)
    # max_f_err = float(np.max(np.abs(F_check - result.F))) if result.F.size else 0.0
    # max_g_err = float(np.max(np.abs(G_check - result.G))) if result.G.size else 0.0
    # print(
    #     f"run {i_run:02d} seed={int(seed_run)} "
    #     f"max|ΔF|={max_f_err:.3e} max|ΔG|={max_g_err:.3e}"
    # )

    final_df = make_dataframe(result.pop)
    final_df.insert(0, 'run', i_run)
    final_df.insert(1, 'seed', seed_run)
    final_rows.append(final_df)

    if SAVE_HISTORY:
        rows = []
        for gen, hist in enumerate(result.history, start=1):
            frame = make_dataframe(hist.pop)
            frame.insert(0, 'run', i_run)
            frame.insert(1, 'seed', seed_run)
            frame.insert(2, 'gen', gen)
            rows.append(frame)
        history_rows.append(pd.concat(rows, ignore_index=True))

if SAVE_HISTORY:
    history_df = pd.concat(history_rows, ignore_index=True)
    history_df['feasible'] = history_df['CV'] <= 0


results_df = pd.concat(final_rows, ignore_index=True)
results_df['feasible'] = results_df['CV'] <= 0
results_df['pareto'] = False
pf_mask = pareto_mask(results_df.loc[results_df['feasible'], obj_names].to_numpy())
results_df.loc[results_df['feasible'] & pf_mask, 'pareto'] = True


# results_df = pd.read_csv(RESULTS_DIR / "final_population.csv")
# history_df = pd.read_csv(RESULTS_DIR / "history_population.csv")

pf_bsf = results_df.loc[results_df['pareto'], obj_names].to_numpy()
ideal, nadir = derive_ideal_and_nadir_from_pf(pf_bsf)

hv = HV(ref_point=np.ones(len(obj_names)), zero_to_one=True, norm_ref_point=False, pf=pf_bsf)
igd = IGD(zero_to_one=True, pf=pf_bsf)
igd_plus = IGDPlus(zero_to_one=True, pf=pf_bsf)
spacing = SpacingIndicator(zero_to_one=True, pf=pf_bsf)

metrics_rows = []
for i_run, df_run in results_df.groupby('run'):
    front = df_run.loc[df_run['feasible'], obj_names].to_numpy()
    metrics_rows.append(
        {
            "run": i_run,
            "n_feasible": int(len(front)),
            "n_pareto": int(df_run['pareto'].sum()),
            "hv": float(hv(front)),
            "igd": float(igd(front)),
            "igd+": float(igd_plus(front)),
            "spacing": float(spacing(front)),
        }
    )

metrics_df = pd.DataFrame(metrics_rows).set_index("run").sort_index()

if SAVE_HISTORY:
    hv_histories = []
    for run_history in history_df.groupby("run"):
        _, df_hist = run_history
        hv_vals = []
        for gen, df_gen in df_hist.groupby("gen"):
            front = df_gen.loc[df_gen["feasible"], obj_names].to_numpy()
            if len(front) == 0:
                hv_vals.append(np.nan)
                continue
            hv_vals.append(float(hv(front)))
        hv_histories.append(np.asarray(hv_vals, dtype=float))

    max_len = max(len(hist) for hist in hv_histories)
    gens = np.arange(1, max_len + 1)
    hv_mat = np.full((N_RUNS, max_len), np.nan)
    for i_run in range(N_RUNS):
        hv_mat[i_run, : len(hv_histories[i_run])] = hv_histories[i_run]

#%%
fig, ax = plt.subplots(figsize=(10, 6))
for i_run, vals in enumerate(hv_histories):
    ax.plot(gens[: len(vals)], vals, color=run_palette[i_run], alpha=0.65, lw=1.8, label=f"run {i_run}")

ax.set_xlabel("Generation")
ax.set_ylabel("Hypervolume")
ax.legend()
ax.grid()
fig.tight_layout()
plt.show()


#%%
metrics_to_plot = ["n_pareto", "hv", "igd", "igd+", "spacing"]
fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(10, 6), sharey=True)
for ax, metric in zip(axes, metrics_to_plot):
    sns.barplot(
        data=metrics_df.reset_index(),
        x=metric,
        y='run',
        hue='run',
        palette=run_palette,
        orient='h',
        dodge=False,
        legend=False,
        ax=ax,
    )
    ax.set_title(metric)
    ax.set_ylabel("run")
    ax.grid(True, axis="x", alpha=0.3)
fig.suptitle("Quality metrics by run")
fig.tight_layout()
plt.show()


#%%
fig, ax = plt.subplots(figsize=(10, 6))
if len(obj_names) == 2:
    for i_run, df_run in results_df.groupby("run"):
        color = run_palette[i_run]
        ax.scatter(
            df_run.loc[df_run["feasible"], obj_names[0]],
            df_run.loc[df_run["feasible"], obj_names[1]],
            color=color,
            s=30,
            label=f"run {i_run}",
        )
    ax.scatter(
        pf_bsf[:, 0],
        pf_bsf[:, 1],
        facecolors="none",
        edgecolors="black",
        s=30,
        linewidths=1,
        label="PF bsf",
    )
    ax.scatter(*ideal, marker="*", s=140, color="tab:green", edgecolors="black", label="ideal")
    ax.scatter(*nadir, marker="D", s=60, color="tab:red", edgecolors="black", label="nadir")
    ax.set_xlabel(obj_names[0])
    ax.set_ylabel(obj_names[1])
    ax.legend()
    ax.grid()
else:
    raise NotImplementedError

plt.show()
#%%

if len(var_names) == 2:
    fig, ax = plt.subplots(figsize=(10, 6))
    for i_run, df_run in results_df.groupby("run"):
        color = run_palette[i_run]
        ax.scatter(
            df_run.loc[df_run["feasible"], var_names[0]],
            df_run.loc[df_run["feasible"], var_names[1]],
            color=color,
            s=30,
            label=f"run {i_run}",
        )
    ax.scatter(
        results_df.loc[results_df['pareto'], var_names[0]],
        results_df.loc[results_df['pareto'], var_names[1]],
        facecolors="none",
        edgecolors="black",
        s=30,
        linewidths=1,
        label="PF bsf",
    )
    ax.set_xlabel(var_names[0])
    ax.set_ylabel(var_names[1])
    ax.legend()
    ax.grid()
else:
    variable_pairplot = sns.pairplot(
        results_df.loc[results_df['pareto'], var_names + ['run']],
        hue="run",
        corner=True,
        diag_kind="hist",
        plot_kws=dict(s=24, alpha=0.85, edgecolor="none"),
    )
plt.show()

#%%

if SAVE_RESULTS:
    RESULTS_DIR.mkdir(exist_ok=True)
    results_df.to_csv(RESULTS_DIR / "final_population.csv", index=False)
    history_df.to_csv(RESULTS_DIR / "history_population.csv", index=False)
    metrics_df.to_csv(RESULTS_DIR / "run_metrics.csv")


#%%

cacaz = results_df[['b_max1', 'j1', 'b_max2', 'j2']]

fig, ax = plt.subplots(figsize=(10, 6))

ax.scatter(cacaz["b_max1"].values, cacaz["j1"].values, label='Coil 1')
ax.scatter(cacaz["b_max2"].values, np.abs(cacaz["j2"].values), label='Coil 2')
ax.set_xlabel("Bmax")
ax.set_ylabel("J")
ax.legend()
ax.grid()
fig.tight_layout()
plt.show()
