# -*- coding: utf-8 -*-
"""
Work-precision sweep behind Section V of the IRM note: IRK at the Gauss-Legendre (GL) and the
Radau IIA (LGR) points against IRM over the problems in problems/, one panel per problem, solve
time on x and dynamics residual on y. This file holds the shared solver settings, finds the
problems, builds, sweeps, measures, records and draws.

  python bench_grid.py run   [<problem>]                     default every problem in PANELS
  python bench_grid.py plot  [paper|landscape] [--width text|column|landscape|<pt>] [--cols N]
  python bench_grid.py table

One problem list (PANELS), one results file (grid_results.csv), one build directory
(grid_build/), and two drawings of the same panels, in imgs/:

  paper      two columns at column width                                 -> bench_paper.pdf
  landscape  five columns at text height, the width of a rotated page    -> bench_all.pdf

A problem is one file, problems/<tag>.py, named by its tag: NAME (what the figure prints),
SOURCE, N_LADDER (the N sweep, steps of sqrt 2), optionally NS (stage count, default 2),
build(integrator_type, N) -> AcadosOcp with model, cost, constraints, initial state, horizon
and solver options set, and optionally post(solver, N), run once on the fresh solver, and
init(solver, N), the initial guess set before every solve. PROBLEMS maps every file in problems/
to its module. The builders take set_common_options and the helpers from here, importing them
inside build and init.

run sweeps N for one problem or the whole list, replacing its rows in the results file and
keeping the others, then redraws both figures; plot without a figure name draws both. A run
without a point, or a problem without a converged run, is left out of the drawing with a
message.

All three run at ns = 2 stages unless the problem file says otherwise, IRM with nq = ns + 1 on
the Radau IIA nodes, the only node set it takes, one integration step per interval, and
refinement goes through N, so the control grid refines with the dynamics and the NLP grows along
the sweep. The stage count is measured, not conventional: over ns = 2, 3, 4, 5 the LGR residual
ratio falls monotonically with the stage count on every problem (cstr 11.4, 6.8, 5.4, 4.4) while
IRM's cost ratio stays near 1.0-1.15 with no trend, so the margin is widest at low order. Past
nq = ns + 1 the ratio does not move at all.

The frontier is total solve time. At a given N all three carry the same NLP dimensions, so QP
work is a term common to them and including it only compresses the ratio. Both clocks are
recorded; time_sim_ms is the integrator alone.
"""

import argparse
import csv
import gc
import importlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, os.pardir)
sys.path.insert(0, HERE)
for sub in ("race_cars", os.path.join("pendulum_on_cart", "common"),
            "furuta_pendulum", "cstr", "chain_mass"):
    sys.path.insert(0, os.path.join(EXAMPLES, sub))
# problem files import this module by name; run as a script it is __main__, and without this
# they would load a second copy whose NS, NQ, NUM_STEPS the sweep never sets
sys.modules.setdefault("bench_grid", sys.modules[__name__])

import numpy as np  # noqa: E402
import casadi as ca  # noqa: E402

from acados_template import AcadosModel  # noqa: E402

BUILD_DIR = os.path.join(HERE, "grid_build")
CSV_PATH = os.path.join(HERE, "grid_results.csv")
META_PATH = os.path.join(HERE, "grid_meta.json")

CSV_FIELDS = ["problem", "method", "N", "ns", "nq", "status", "nlp_iter",
              "time_ms", "time_sim_ms", "int_r", "note"]

N_THETA = 10

WARMUP = 2
REPEATS = 10
OUTER_REPS = 5

# method: integrator type and collocation type, run and drawn in this order
METHODS = {"IRK_GL": ("IRK", "GAUSS_LEGENDRE"),
           "IRK_LGR": ("IRK", "GAUSS_RADAU_IIA"),
           "IRM": ("IRM", "GAUSS_RADAU_IIA")}

# panel order is the order written here
PANELS = ("chain", "cstr", "furuta_pendulum", "orbit", "pendulum_on_cart",
          "pendulum_dae", "pmsm", "race_cars", "rsm", "vdp")

FIGURES = {
    "paper": dict(
        width="column", ncols=2, path=os.path.join("imgs", "bench_paper"),
        fs_label=9, fs_title=9, fs_tick=8, fs_legend=8, fs_settings=8,
        margin_l_pt=38.0, margin_b_pt=27.0, margin_t_pt=22.0, vgap_pt=33.0,
        ms=2.3),
    "landscape": dict(
        width="landscape", ncols=4, path=os.path.join("imgs", "bench_all"),
        fs_label=10, fs_title=10, fs_tick=9, fs_legend=9, fs_settings=9,
        margin_l_pt=40.0, margin_b_pt=30.0, margin_t_pt=24.0, vgap_pt=36.0,
        ms=4.3),
}


# ---------------------------------------------------------------- the problems

NS = 2
NQ = 3
NUM_STEPS = 1


def set_common_options(ocp, integrator_type, N, Tf, hessian="EXACT", globalization=None,
                       max_iter=400):
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = Tf
    ocp.solver_options.nlp_solver_type = "SQP"
    ocp.solver_options.nlp_solver_max_iter = max_iter
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.hessian_approx = hessian
    if hessian == "EXACT":
        ocp.solver_options.regularize_method = "PROJECT"
    if globalization is not None:
        ocp.solver_options.globalization = globalization
    ocp.solver_options.integrator_type = integrator_type
    ocp.solver_options.sim_method_num_stages = NS
    ocp.solver_options.sim_method_num_steps = NUM_STEPS
    ocp.solver_options.sim_method_newton_iter = 10
    ocp.solver_options.sim_method_newton_tol = 1e-8
    ocp.solver_options.collocation_type = "GAUSS_RADAU_IIA"
    ocp.solver_options.sim_method_export_stages = True
    if integrator_type == "IRM":
        ocp.solver_options.sim_method_num_quads = NQ


def implicit_model(name, x, u, f_expl):
    model = AcadosModel()
    model.x, model.u = x, u
    model.xdot = ca.SX.sym("xdot", x.rows())
    model.f_expl_expr = f_expl
    model.f_impl_expr = model.xdot - f_expl
    model.name = name
    return model


def linear_guess(solver, N, x_a, x_b, u_a, u_b):
    """Straight line from (x_a, u_a) at t0 to (x_b, u_b) at tf: SOCS INIT = 1, ICLOCS2's guess."""
    solver.reset()
    x_a, x_b, u_a, u_b = (np.asarray(v, float) for v in (x_a, x_b, u_a, u_b))
    for k in range(N + 1):
        tau = k / N
        solver.set(k, "x", (1 - tau) * x_a + tau * x_b)
        if k < N:
            solver.set(k, "u", (1 - tau) * u_a + tau * u_b)


PROBLEMS = {tag: importlib.import_module(f"problems.{tag}")
            for tag in sorted(f[:-3] for f in os.listdir(os.path.join(HERE, "problems"))
                              if f.endswith(".py"))}


def stages(tag):
    ns = getattr(PROBLEMS[tag], "NS", 2)
    return ns, ns + 1


# ---------------------------------------------------------------- the sweep

def make_solver(ocp, tag, method, N):
    """The method, the stage counts and N go in the build name, so runs cannot share a build."""
    from acados_template import AcadosOcpSolver

    quads = f"q{NQ}" if method == "IRM" else ""
    name = f"g_{tag}_{method.lower()}_s{NS}{quads}_N{N}"
    ocp.model.name = name
    ocp.code_gen_options.code_export_directory = os.path.join(BUILD_DIR, name)
    ocp.code_gen_options.json_file = f"{name}.json"
    return AcadosOcpSolver(ocp, verbose=False, build=False, generate=False)


class bench_config:
    """The builders read NS/NQ/NUM_STEPS as module globals of this file."""

    def __init__(self, tag):
        self.ns, self.nq = stages(tag)

    def __enter__(self):
        global NS, NQ, NUM_STEPS
        self.saved = (NS, NQ, NUM_STEPS)
        NS, NQ, NUM_STEPS = self.ns, self.nq, 1
        return self

    def __exit__(self, *exc):
        global NS, NQ, NUM_STEPS
        NS, NQ, NUM_STEPS = self.saved
        return False


def timed_solve(solver, init=None):
    """Min over repeats: the solve is deterministic, so the spread is pure OS jitter."""
    def start():
        if init is None:
            solver.reset(reset_x_to_x0_bar=True)
        else:
            init(solver, solver.N)

    for _ in range(WARMUP):
        start()
        solver.solve()
    best, best_sim, iters, status = np.inf, np.inf, set(), 0
    for _ in range(REPEATS):
        start()
        status = solver.solve()
        best = min(best, float(solver.get_stats("time_tot")))
        best_sim = min(best_sim, float(solver.get_stats("time_sim")))
        iters.add(int(solver.get_stats("nlp_iter")))
    return 1e3 * best, 1e3 * best_sim, status, iters


def interval_residuals(solver, res):
    """Per interval: the integrated residual h * sum_q w_q ||r(t_q)||_2^2, IRM's objective on that
    interval, with Gauss-Legendre at N_THETA nodes."""
    opts = solver.ocp.solver_options
    time_steps = np.atleast_1d(opts.time_steps).astype(float)
    num_steps = np.broadcast_to(np.atleast_1d(opts.sim_method_num_steps), (len(res),)).astype(int)
    w = 0.5 * np.polynomial.legendre.leggauss(N_THETA)[1]
    out = np.zeros(len(res))
    for k, r_k in enumerate(res):
        h = time_steps[k] / num_steps[k]
        out[k] = h * float(np.sum(w * np.sum(r_k**2, axis=-1)))
    return out


def time_at(points, target):
    """Log-log interpolate the time needed to reach a residual target."""
    t = np.log([p[0] for p in points])
    r = np.log([p[1] for p in points])
    slope, intercept = np.polyfit(r, t, 1)
    return float(np.exp(slope * np.log(target) + intercept))


def profile(ratio_k):
    head = " ".join(f"{r:5.2f}" for r in ratio_k[:3])
    return (f"min {np.nanmin(ratio_k):5.2f}  med {np.nanmedian(ratio_k):5.2f}  "
            f"max {np.nanmax(ratio_k):5.2f}  k=0,1,2: {head}")


def save_rows(tag, rows):
    old = []
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, newline="") as f:
            old = [r for r in csv.DictReader(f) if r.get("problem") != tag]
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(old + rows)


def env_info():
    """The machine and software paragraph, recorded rather than remembered."""
    import platform
    import subprocess

    def run(cmd, cwd=None):
        try:
            out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10)
            return out.stdout.strip().splitlines()[0] if out.stdout.strip() else None
        except Exception:
            return None

    cpu = None
    try:
        with open("/proc/cpuinfo") as f:
            for ln in f:
                if ln.startswith("model name"):
                    cpu = ln.split(":", 1)[1].strip()
                    break
    except OSError:
        pass

    acados_root = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir, os.pardir))
    threads = {k: os.environ[k] for k in
               ("OMP_NUM_THREADS", "ACADOS_NUM_THREADS", "MKL_NUM_THREADS")
               if k in os.environ}
    return {"platform": platform.platform(), "cpu": cpu, "python": platform.python_version(),
            "compiler": run(["cc", "--version"]), "thread_env": threads or "unset",
            "acados_commit": run(["git", "rev-parse", "HEAD"], cwd=acados_root),
            "acados_status_dirty": bool(run(["git", "status", "--porcelain"], cwd=acados_root)),
            "warmup": WARMUP, "repeats": REPEATS, "n_theta": N_THETA}


def save_meta(tag, meta):
    all_meta = {}
    if os.path.exists(META_PATH):
        with open(META_PATH) as f:
            all_meta = json.load(f)
    all_meta[tag] = meta
    all_meta["_env"] = env_info()
    with open(META_PATH, "w") as f:
        json.dump(all_meta, f, indent=2, sort_keys=True)


def solver_meta(solver, N):
    d = solver.ocp.dims
    return {"nx": int(d.nx), "nu": int(d.nu), "nz": int(d.nz), "nbx": int(d.nbx),
            "nbu": int(d.nbu), "nh": int(d.nh), "nphi": int(d.nphi), "ns": int(d.ns),
            "N": int(N), "T": float(solver.ocp.solver_options.tf)}


def run_problem(tag):
    problem = PROBLEMS[tag]
    build, sweep = problem.build, problem.N_LADDER
    post, init = getattr(problem, "post", None), getattr(problem, "init", None)
    ns, nq = stages(tag)

    start = "example initial guess" if init is not None else "start at x0"
    print(f"\n{problem.NAME} ({tag})   N={sweep[0]}..{sweep[-1]}   one step per interval   "
          f"ns={ns}  nq={nq}   {start}, min over {OUTER_REPS} constructions of min over "
          f"{REPEATS} repeats after {WARMUP} warmup")
    irks = [m for m in METHODS if m != "IRM"]
    hdr = (f"  {'N':>5}  {'method':<8}{'iter':>6}{'time[ms]':>10}{'sim[ms]':>10}{'int(r)':>12}"
           + "".join(f"{m.removeprefix('IRK_') + '/IRM':>9}" for m in irks))
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    rows, meta = [], None
    for N in sweep:
        per = {}
        for method, (integrator_type, collocation) in METHODS.items():
            rec = {"problem": tag, "method": method, "N": N, "ns": ns,
                   "nq": nq if method == "IRM" else ""}
            tot, sim = [], []
            failed = False
            for rep in range(OUTER_REPS):
                solver = None
                try:
                    with bench_config(tag):
                        ocp = build(integrator_type, N)
                        ocp.solver_options.collocation_type = collocation
                        solver = make_solver(ocp, tag, method, N)
                        if post is not None:
                            post(solver, N)
                        ms, sim_ms, status, iters = timed_solve(solver, init)
                        if rep == 0:
                            res = solver.get_residual(N_THETA)
                    if rep == 0:
                        per[method] = interval_residuals(solver, res)
                        r_int = float(np.sum(per[method]))
                    if meta is None:
                        meta = solver_meta(solver, N)
                except Exception as e:
                    print(f"  {N:>5}  {method:<8}  RAISED {type(e).__name__}: {e}")
                    rec["note"] = f"{type(e).__name__}: {e}"
                    failed = True
                    break
                finally:
                    del solver
                    gc.collect()
                tot.append(ms)
                sim.append(sim_ms)
            if failed:
                rows.append(rec)
                continue

            it = "/".join(str(i) for i in sorted(iters))
            rec.update({"status": status, "nlp_iter": it, "time_ms": f"{min(tot):.4f}",
                        "time_sim_ms": f"{min(sim):.4f}", "int_r": f"{r_int:.6e}"})
            rows.append(rec)
            ratio = ""
            if method == "IRM":
                ratio = "".join(f"{np.sum(per[m]) / np.sum(per['IRM']):8.2f}x" if m in per
                                else " " * 9 for m in irks)
            flag = "" if status == 0 else f"  status {status}"
            print(f"  {N:>5}  {method:<8}{it:>6}{min(tot):>10.2f}{min(sim):>10.2f}"
                  f"{r_int:>12.3e}{ratio}{flag}")
        for m in irks:
            if m in per and "IRM" in per:
                print(f"         {m.removeprefix('IRK_')}/IRM per interval  "
                      f"{profile(per[m] / per['IRM'])}")

    save_rows(tag, rows)
    if meta is not None:
        save_meta(tag, meta)
    n_raised = sum(1 for r in rows if "note" in r)
    n_bad = sum(1 for r in rows if r.get("status") not in (None, 0))
    print(f"\n  {len(rows)} rows for '{tag}' written to {os.path.basename(CSV_PATH)}"
          f", {n_bad} returned a nonzero status, {n_raised} raised before producing numbers\n")


# ---------------------------------------------------------------- reading back

def read_rows():
    if not os.path.exists(CSV_PATH):
        raise SystemExit(f"no {CSV_PATH}; run the sweep first")
    out = {}
    with open(CSV_PATH, newline="") as f:
        for r in csv.DictReader(f):
            def num(key):
                try:
                    return float(r[key])
                except (TypeError, ValueError):
                    return None
            rec = {"method": r["method"], "N": int(r["N"]),
                   "status": int(r["status"]) if r["status"] else None,
                   "time_ms": num("time_ms"), "time_sim_ms": num("time_sim_ms"),
                   "int_r": num("int_r"), "note": r.get("note", "")}
            if rec["int_r"] is not None:
                rec["int_r"] *= 0.5     # the file holds h sum_q w_q ||r||^2, the note's residual has the 1/2
            rec["placed"] = rec["time_ms"] is not None and rec["int_r"] is not None \
                and rec["int_r"] > 0.0
            rec["ok"] = rec["placed"] and rec["status"] == 0
            out.setdefault(r["problem"], []).append(rec)
    return out


def read_meta():
    if not os.path.exists(META_PATH):
        return {}
    with open(META_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------- the figure

PT = 1.0 / 72.27
TEXT_H_PT = 696.0

# The figure must be generated at the width it will be placed at and included with no
# scaling, because every size here and in FIGURES is an absolute size on the page. Include
# it at any other width and all of them scale with it. 'landscape' is the text height, for
# a figure placed on a rotated page.
WIDTHS_PT = {"text": 516.0, "column": 252.0, "landscape": TEXT_H_PT}

MARGIN_R_PT = 8.0
HGAP_PT = 26.0
LEGEND_H_PT = 13.0
PANEL_ASPECT = 0.70


class Geometry:
    def __init__(self, width_pt, ncols, spec):
        self.width_pt, self.ncols = width_pt, ncols
        self.fig_w = width_pt * PT
        self.margin_l, self.margin_r = spec["margin_l_pt"] * PT, MARGIN_R_PT * PT
        self.margin_b, self.margin_t = spec["margin_b_pt"] * PT, spec["margin_t_pt"] * PT
        self.hgap, self.vgap = HGAP_PT * PT, spec["vgap_pt"] * PT
        self.panel_w = (self.fig_w - self.margin_l - self.margin_r
                        - (ncols - 1) * self.hgap) / ncols
        self.panel_h = PANEL_ASPECT * self.panel_w
        self.text_h = TEXT_H_PT * PT

    def rect(self, i, j, fig_h, margin_t):
        return [(self.margin_l + j * (self.panel_w + self.hgap)) / self.fig_w,
                1.0 - (margin_t + (i + 1) * self.panel_h + i * self.vgap) / fig_h,
                self.panel_w / self.fig_w, self.panel_h / fig_h]

# Plots.jl palette(:default), entries 1 to 3, read off the installed Julia
COLOR = {"IRK_GL": (0.0, 0.6056031704619725, 0.9786801190138923),
         "IRM": (0.8888735440600661, 0.435649148506399, 0.2781230452972764),
         "IRK_LGR": (0.24222393333911896, 0.6432750821113586, 0.304448664188385)}

STYLE = {
    "IRK_GL": dict(marker="o", mfc=COLOR["IRK_GL"], mec=COLOR["IRK_GL"]),
    "IRK_LGR": dict(marker="D", mfc=COLOR["IRK_LGR"], mec=COLOR["IRK_LGR"]),
    "IRM": dict(marker="s", mfc="none", mec=COLOR["IRM"], mew=0.8),
}

LABEL = {"IRK_GL": "IRK, GL", "IRK_LGR": "IRK, LGR", "IRM": "IRM"}
LW_JOIN = 0.5    # the line joining a method's points in mesh order


def fail_style(method, ms):
    """Same cross for all, in the method's own colour, so a failure keeps its identity."""
    return dict(marker="x", ms=ms, mfc="none", mec=COLOR[method], mew=0.95)


def tex_escape(s):
    import matplotlib.pyplot as plt
    return s.replace("_", r"\_").replace("&", r"\&") if plt.rcParams["text.usetex"] else s


def padded(lo, hi, frac=0.10, floor=0.10):
    """Pad in decades, as a fraction of the data's own span, so a five-decade residual axis
    and a one-decade time axis get the same visual margin. A fixed factor such as 1.3 is
    a wide margin on the second and invisible on the first. Rounding outward to
    half-decades on top of it leaves a third of the time axis empty."""
    a, b = math.log10(lo), math.log10(hi)
    p = max(frac * (b - a), floor)
    return 10.0 ** (a - p), 10.0 ** (b + p)


def pin(v, lim, inset=0.06):
    """Clamp to just inside a log axis, so a marker on the edge is drawn whole."""
    lo, hi = math.log10(lim[0]) + inset, math.log10(lim[1]) - inset
    return 10.0 ** min(max(math.log10(v), lo), hi)


def width_pt(width):
    return WIDTHS_PT[width] if width in WIDTHS_PT else float(width)


def make_figure(fig, width=None, ncols=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.lines import Line2D
    from acados_template import latexify_plot

    spec = FIGURES[fig]
    width = spec["width"] if width is None else width
    ncols = spec["ncols"] if ncols is None else ncols
    path = os.path.join(HERE, spec["path"])
    ms = spec["ms"]

    latexify_plot()
    plt.rcParams.update({"axes.labelsize": spec["fs_label"], "axes.titlesize": spec["fs_title"],
                         "legend.fontsize": spec["fs_legend"], "xtick.labelsize": spec["fs_tick"],
                         "ytick.labelsize": spec["fs_tick"]})

    data = read_rows()
    tags = [t for t in PANELS if t in data]
    if not tags:
        raise SystemExit("none of the problems in PANELS has rows in the results file")
    absent = [t for t in PANELS if t not in data]
    if absent:
        print(f"'{fig}' drawn without problems that have no rows: " + ", ".join(absent))

    missing = [f"{t} {r['method']} N={r['N']}"
               for t in tags for r in data[t] if not r["placed"]]
    if missing:
        print("drawn without these runs, which produced no point: " + ", ".join(missing))

    pts, lims = {}, {}
    for tag in tags:
        pts[tag] = [(r["time_ms"], r["int_r"], r) for r in data[tag] if r["placed"]]
        xs = [x for x, y, r in pts[tag] if r["ok"]]
        ys = [y for x, y, r in pts[tag] if r["ok"]]
        if not xs:
            print(f"'{tag}' has no converged run to scale on, panel dropped")
            continue
        lims[tag] = (padded(min(xs), max(xs)), padded(min(ys), max(ys)))
    tags = [t for t in tags if t in lims]

    g = Geometry(width_pt(width), ncols, spec)
    nrows = math.ceil(len(tags) / ncols)
    spare = nrows * ncols - len(tags)
    legend_h = 0.0 if spare >= 1 else LEGEND_H_PT * PT
    margin_t = g.margin_t
    fig_h = margin_t + nrows * g.panel_h + (nrows - 1) * g.vgap + g.margin_b + legend_h

    figure = plt.figure(figsize=(g.fig_w, fig_h))
    for n, tag in enumerate(tags):
        i, j = divmod(n, ncols)
        xlim, ylim = lims[tag]
        ax = figure.add_axes(g.rect(i, j, fig_h, margin_t))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True, which="both", color="0.8", alpha=0.3, lw=0.4)
        ax.tick_params(length=2, width=0.5, pad=1.5)
        for s in ax.spines.values():
            s.set_linewidth(0.5)

        for method in METHODS:
            # joined in mesh order, so the j-th point along a line is the j-th mesh for every method
            good = [(x, y) for _, x, y in sorted((r["N"], x, y) for x, y, r in pts[tag]
                                                 if r["method"] == method and r["ok"])]
            if good:
                ax.plot(*zip(*good), ls="-", lw=LW_JOIN, color=COLOR[method], zorder=2, ms=ms,
                        **STYLE[method])
            bad = [(pin(x, xlim), pin(y, ylim)) for x, y, r in pts[tag]
                   if r["method"] == method and not r["ok"]]
            if bad:
                ax.plot(*zip(*bad), ls="none", zorder=3, **fail_style(method, ms))

        ns, nq = stages(tag)
        ax.set_title(tex_escape(PROBLEMS[tag].NAME), fontsize=spec["fs_title"], loc="left",
                     pad=spec["fs_title"] + 3.5)
        ax.annotate(f"$K={PROBLEMS[tag].N_LADDER[0]}$, $N_s={ns}$, $N_q={nq}$",
                    xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, 2.5),
                    textcoords="offset points", ha="left", va="bottom",
                    fontsize=spec["fs_settings"])

        # the time axis spans about a decade, so decade ticks alone leave it with one label
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    handles = [Line2D([], [], ls="-", lw=LW_JOIN, color=COLOR[m], label=LABEL[m], ms=ms, **STYLE[m])
               for m in METHODS]

    if spare >= 1:
        i, j = divmod(len(tags), ncols)
        cell = figure.add_axes(g.rect(i, j, fig_h, margin_t))
        cell.axis("off")
        cell.legend(handles=handles, loc="center", frameon=False, handletextpad=0.4,
                    borderpad=0.0, labelspacing=0.8, fontsize=spec["fs_legend"])
    else:
        figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                      handletextpad=0.4, columnspacing=1.4, labelspacing=0.5,
                      fontsize=spec["fs_legend"], bbox_to_anchor=(0.5, 0.0))

    figure.text((g.margin_l + (g.fig_w - g.margin_l - g.margin_r) / 2.0) / g.fig_w,
                (legend_h + 6.0 * PT) / fig_h,
                "solve time [ms]", ha="center", va="bottom", fontsize=spec["fs_label"])
    figure.text(4.0 * PT / g.fig_w,
                1.0 - (margin_t + (nrows * g.panel_h + (nrows - 1) * g.vgap) / 2.0) / fig_h,
                "post-assessed residual", ha="left", va="center",
                rotation="vertical", fontsize=spec["fs_label"])

    os.makedirs(os.path.dirname(path), exist_ok=True)
    figure.savefig(f"{path}.pdf")
    plt.close(figure)

    print(f"{len(tags)} panels, {ncols} x {nrows}, panel {g.panel_w / PT:.1f} x "
          f"{g.panel_h / PT:.1f} pt ({g.panel_w * 25.4:.1f} mm), "
          f"figure {g.width_pt:.1f} x {fig_h / PT:.1f} pt "
          f"({100 * fig_h / g.text_h:.0f}% of textheight)")
    print(f"include at \\includegraphics[width={g.width_pt:.0f}pt] with no scaling, "
          f"or text at {spec['fs_label']} pt becomes {spec['fs_label'] * 252 / g.width_pt:.1f} pt "
          f"in a column")
    print(f"-> {os.path.basename(path)}.pdf")
    for tag in tags:
        (x0, x1), (y0, y1) = lims[tag]
        print(f"  {tag:<16} x {x0:>8.3g} .. {x1:<8.3g} ms   y {y0:>9.3g} .. {y1:<9.3g}"
              f" ({math.log10(y1 / y0):.1f} decades)")


# ---------------------------------------------------------------- the table

def features_of(m):
    f = []
    if m.get("nz"):
        f.append("DAE")
    if m.get("nbu"):
        f.append("input bounds")
    if m.get("nbx"):
        f.append("state bounds")
    if m.get("nh"):
        f.append("nonlinear path")
    if m.get("nphi"):
        f.append("convex-over-nonlinear")
    if m.get("ns"):
        f.append("slacks")
    return ", ".join(f) if f else "unconstrained"


def make_table():
    data, meta = read_rows(), read_meta()
    tags = [t for t in PANELS if t in data]

    rows = []
    for tag in tags:
        coarse = min((r for r in data[tag] if r["method"] == "IRK_GL" and r["ok"]),
                     key=lambda r: r["N"], default=None)
        m = meta.get(tag, {})
        rows.append({
            "problem": PROBLEMS[tag].NAME, "tag": tag,
            "nx": m.get("nx"), "nu": m.get("nu"), "nz": m.get("nz"),
            "N": PROBLEMS[tag].N_LADDER, "T": m.get("T"),
            "features": features_of(m),
            "share": coarse["time_sim_ms"] / coarse["time_ms"] if coarse else None,
            "source": PROBLEMS[tag].SOURCE,
        })

    def fmt(r):
        return (r["problem"], r["tag"], str(r["nx"]), str(r["nu"]), str(r["nz"]),
                f"{r['N'][0]}-{r['N'][-1]}", f"{r['T']:.4g}" if r["T"] is not None else "?",
                r["features"], f"{r['share']:.2f}" if r["share"] is not None else "no IRK run",
                r["source"])

    head = ("problem", "tag", "nx", "nu", "nz", "N", "T [s]", "features", "int. share", "source")
    body = [fmt(r) for r in rows]
    width = [max(len(h), *(len(b[k]) for b in body)) for k, h in enumerate(head)]
    line = "  ".join(h.ljust(w) for h, w in zip(head, width))
    print(line)
    print("-" * len(line))
    for b in body:
        print("  ".join(c.ljust(w) for c, w in zip(b, width)))

    env = meta.get("_env")
    if env:
        print("\nmachine and software, for the protocol paragraph")
        for k in ("cpu", "platform", "compiler", "thread_env", "python", "acados_commit",
                  "acados_status_dirty", "warmup", "repeats", "n_theta"):
            print(f"  {k:<20} {env.get(k)}")


# ---------------------------------------------------------------- entry point

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="run", choices=("run", "plot", "table"))
    ap.add_argument("target", nargs="?", default=None,
                    help="run: a problem tag, default every problem in PANELS; "
                         "plot: a figure name (paper, landscape), default both")
    ap.add_argument("--width", default=None,
                    help="override the figure's width: 'text', 'column', 'landscape', or pt. "
                         "Every font size is absolute, so include it at exactly this width")
    ap.add_argument("--cols", type=int, default=None, help="override the figure's panels per row")
    args = ap.parse_args()

    if args.action == "plot":
        figs = list(FIGURES) if args.target is None else [args.target]
        if any(f not in FIGURES for f in figs):
            raise SystemExit(f"plot takes a figure name: {', '.join(FIGURES)}")
        for fig in figs:
            make_figure(fig, args.width, args.cols)
        return
    if args.action == "table":
        return make_table()

    if args.target is None:
        tags = PANELS
    elif args.target in PROBLEMS:
        tags = (args.target,)
    else:
        raise SystemExit(f"unknown problem '{args.target}'; problems: {', '.join(PROBLEMS)}")
    os.makedirs(BUILD_DIR, exist_ok=True)
    for tag in tags:
        run_problem(tag)
    if any(t in PANELS for t in tags):
        for fig in FIGURES:
            try:
                make_figure(fig)
            except SystemExit as e:
                print(f"'{fig}' not drawn: {e}")


if __name__ == "__main__":
    raise SystemExit(main())
