# -*- coding: utf-8 -*-
"""
Prothero-Robinson stiff test for Section V-B of the IRM note

    x' = lam (x - sin t) + cos t,   t in [0, 10],   x(t) = sin t + x(0) exp(lam t)

as an OCP with no control and zero cost, on bench_grid.set_common_options with the stage counts set
per build. acados restarts the integrator clock t at 0 on every shooting interval, so the
interval's start time t_k = k h is the stage parameter p[0] and lam is p[1]: one build per
(method, K, N_s) serves every lam and x(0). Solves and draws in one pass:

  (a) node error of the stiff transient, lam = -1e6, x(0) = 1, K = 20, N_s = 4, N_q = 5, all three
      methods
  (b) IRM's one-step factor rho(h lam) for N_s = 1..4, N_q = N_s + 1, K = 10 (h = 1), measured as
      x_1(x(0) = 1) - x_1(x(0) = 0) against the least-squares theory and its limit
      rho_inf = (-1)^N_s / (N_s + 1)

Run:  python prothero_robinson.py      writes imgs/prothero_robinson.pdf
"""

import math
import os
import sys

import numpy as np
import casadi as ca
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import bench_grid as bg  # noqa: E402
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver, latexify_plot  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(HERE, "prothero_robinson_build")
FIGURE = os.path.join(HERE, "imgs", "prothero_robinson.pdf")

T_END = 10.0
LAM_A, X0_A, K_A, NS_A = -1.0e6, 1.0, 20, 4
K_B = 10
NS_B = (1, 2, 3, 4)
H_LAM_B = -np.logspace(-1, 6, 29)
H_LAM_FINE = -np.logspace(-1, 6, 400)

PAPER = bg.FIGURES["paper"]
MARGIN_L_PT, MARGIN_R_PT, GAP_PT = 41.0, 26.0, 16.0
MARGIN_T_PT = 12.0
PANEL_H_PT = 101.2
LW = 0.8
LW_RHO = 1.0     # the curves of the right panel: the colour of IRM, told apart by line style
COLOR_RHO = bg.COLOR["IRM"]
DASH_RHO = {1: "-", 2: (0, (4, 1.5)), 3: (0, (4, 1.2, 1, 1.2)), 4: (0, (1, 1))}   # by N_s
FS_INSET = 7


def build_ocp(method, K, ns):
    integrator_type, collocation = bg.METHODS[method]
    x = ca.SX.sym("x")
    t = ca.SX.sym("t")
    p = ca.SX.sym("p", 2)
    time = p[0] + t
    f = p[1] * (x - ca.sin(time)) + ca.cos(time)

    model = AcadosModel()
    model.x, model.p, model.t = x, p, t
    model.xdot = ca.SX.sym("xdot")
    model.f_expl_expr = f
    model.f_impl_expr = model.xdot - f
    model.cost_expr_ext_cost = ca.SX.zeros(1)
    model.cost_expr_ext_cost_e = ca.SX.zeros(1)

    ocp = AcadosOcp()
    ocp.model = model
    ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"
    ocp.constraints.x0 = np.array([X0_A])
    ocp.parameter_values = np.array([0.0, LAM_A])

    bg.NS, bg.NQ, bg.NUM_STEPS = ns, ns + 1, 1
    bg.set_common_options(ocp, integrator_type, K, T_END)
    ocp.solver_options.collocation_type = collocation
    return ocp


def make_solver(method, K, ns):
    ocp = build_ocp(method, K, ns)
    quads = f"q{ns + 1}" if method == "IRM" else ""
    name = f"pr_{method.lower()}_s{ns}{quads}_K{K}"
    ocp.model.name = name
    ocp.code_gen_options.code_export_directory = os.path.join(BUILD_DIR, name)
    ocp.code_gen_options.json_file = f"{name}.json"
    ocp.make_consistent(verbose=False)
    fresh = not os.path.isfile(os.path.join(BUILD_DIR, name, f"libacados_ocp_solver_{ocp.name}.so"))
    return AcadosOcpSolver(ocp, verbose=False, build=fresh, generate=fresh)


def solve(solver, K, lam, x0):
    h = T_END / K
    for k in range(K + 1):
        solver.set(k, "p", np.array([k * h, lam]))
    solver.set(0, "lbx", np.array([x0]))
    solver.set(0, "ubx", np.array([x0]))
    solver.reset(reset_x_to_x0_bar=True)
    status = solver.solve()
    if status != 0:
        raise RuntimeError(f"{solver.ocp.model.name}: status {status} at lam = {lam:g}, x(0) = {x0:g}; "
                           "the solve is linear, so the model or the options are wrong")
    x = np.array([float(solver.get(k, "x")[0]) for k in range(K + 1)])
    return x, int(solver.get_stats("nlp_iter"))


def lagrange(nodes, theta):
    theta = np.atleast_1d(np.asarray(theta, float))
    V, D = np.zeros((len(theta), len(nodes))), np.zeros((len(theta), len(nodes)))
    for j in range(len(nodes)):
        p = np.poly1d([1.0])
        for m in range(len(nodes)):
            if m != j:
                p = p * np.poly1d([1.0, -nodes[m]]) / (nodes[j] - nodes[m])
        V[:, j], D[:, j] = p(theta), p.deriv()(theta)
    return V, D


def rho_irm(c, nq, h_lam):
    """rho(h lam) = p(1) for the degree-N_s polynomial p on the nodes 0 and c with p(0) = 1 that
    minimises sum_q w_q (p'(theta_q) - h lam p(theta_q))^2 over the nq-point Gauss-Legendre rule
    on [0, 1]: IRM's step on x' = lam x. h_lam = -inf gives rho_inf, from min sum_q w_q p(theta_q)^2."""
    nodes = np.concatenate(([0.0], c))
    theta, w = np.polynomial.legendre.leggauss(nq)
    theta, w = 0.5 * (theta + 1.0), 0.5 * w
    V, D = lagrange(nodes, theta)
    M = np.sqrt(w)[:, None] * (V if math.isinf(h_lam) else D - h_lam * V)
    a = np.linalg.lstsq(M[:, 1:], -M[:, 0], rcond=None)[0]
    return float(lagrange(nodes, 1.0)[0][0] @ np.concatenate(([1.0], a)))


def run_a():
    h = T_END / K_A
    t = h * np.arange(K_A + 1)
    exact = np.sin(t) + X0_A * np.exp(LAM_A * t)
    print(f"(a) lam = {LAM_A:g}, x(0) = {X0_A:g}, K = {K_A}, N_s = {NS_A}, N_q = {NS_A + 1}")
    err = {}
    for method in bg.METHODS:
        x, it = solve(make_solver(method, K_A, NS_A), K_A, LAM_A, X0_A)
        err[method] = np.abs(x - exact)
        print(f"  {method:<8} SQP iterations {it}   |e_1..e_6| "
              + " ".join(f"{e:.1e}" for e in err[method][1:7])
              + f"   |e_k|, k >= 7: {err[method][7:].min():.1e} .. {err[method][7:].max():.1e}")
    return t, err


def run_b():
    h = T_END / K_B
    print(f"\n(b) IRM, K = {K_B}, h = {h:g}, {len(H_LAM_B)} values of h lam from {H_LAM_B[0]:g} to "
          f"{H_LAM_B[-1]:g}, theory on {len(H_LAM_FINE)}")
    rho = {}
    for ns in NS_B:
        nq = ns + 1
        solver = make_solver("IRM", K_B, ns)
        c = solver.get_butcher_tableau(ns)[2]
        measured, iters = [], set()
        for h_lam in H_LAM_B:
            (x1, it1), (x0, it0) = (solve(solver, K_B, h_lam / h, x_0) for x_0 in (1.0, 0.0))
            measured.append(x1[1] - x0[1])
            iters |= {it1, it0}
        measured = np.array(measured)
        theory = np.array([rho_irm(c, nq, h_lam) for h_lam in H_LAM_B])
        rho[ns] = (measured, np.array([rho_irm(c, nq, h_lam) for h_lam in H_LAM_FINE]))
        print(f"  N_s = {ns}, N_q = {nq}: SQP iterations {'/'.join(map(str, sorted(iters)))}   "
              f"max |measured - theory| / |theory| {np.max(np.abs(measured - theory) / np.abs(theory)):.1e}   "
              f"rho({H_LAM_B[-1]:g}) measured {measured[-1]:+.7f} theory {theory[-1]:+.7f}   "
              f"rho_inf {rho_irm(c, nq, -math.inf):+.10f}, (-1)^N_s/(N_s+1) {(-1) ** ns / (ns + 1):+.10f}")
    return rho


def draw(t, err, rho):
    PT = bg.PT
    latexify_plot()
    plt.rcParams.update({"axes.labelsize": PAPER["fs_label"], "axes.titlesize": PAPER["fs_title"],
                         "legend.fontsize": PAPER["fs_legend"], "xtick.labelsize": PAPER["fs_tick"],
                         "ytick.labelsize": PAPER["fs_tick"]})

    fig_w = bg.width_pt("column") * PT
    margin_l, margin_r, gap = MARGIN_L_PT * PT, MARGIN_R_PT * PT, GAP_PT * PT
    margin_b, margin_t, legend_h = PAPER["margin_b_pt"] * PT, MARGIN_T_PT * PT, bg.LEGEND_H_PT * PT
    panel_w = (fig_w - margin_l - margin_r - gap) / 2.0
    panel_h = PANEL_H_PT * PT
    fig_h = margin_t + panel_h + margin_b + legend_h
    y0 = margin_b + legend_h
    figure = plt.figure(figsize=(fig_w, fig_h))
    ax_a = figure.add_axes([margin_l / fig_w, y0 / fig_h, panel_w / fig_w, panel_h / fig_h])
    ax_b = figure.add_axes([(margin_l + panel_w + gap) / fig_w, y0 / fig_h, panel_w / fig_w,
                            panel_h / fig_h])
    for ax in (ax_a, ax_b):
        ax.grid(True, which="major", color="0.8", alpha=0.3, lw=0.4)
        ax.tick_params(length=2, width=0.5, pad=1.5)
        for s in ax.spines.values():
            s.set_linewidth(0.5)

    ax_a.set_yscale("log")
    for method in bg.METHODS:
        ax_a.plot(t[1:], err[method][1:], color=bg.COLOR[method], lw=LW, ms=PAPER["ms"],
                  **bg.STYLE[method])
    lo, hi = bg.padded(min(e[1:].min() for e in err.values()), max(e[1:].max() for e in err.values()))
    ax_a.set_ylim(lo, hi)
    step = max(1, math.ceil((math.log10(hi) - math.log10(lo)) / 4.0))
    ax_a.set_yticks([10.0 ** d for d in range(math.ceil(math.log10(lo)), math.floor(math.log10(hi)) + 1)
                     if d % step == 0])
    ax_a.yaxis.set_minor_locator(mticker.NullLocator())
    ax_a.set_xlim(0.0, T_END)
    ax_a.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax_a.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_a.annotate("Nodal error", xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, 2.5),
                  textcoords="offset points", ha="left", va="bottom", fontsize=PAPER["fs_title"])

    ax_b.set_xscale("log")
    for ns in NS_B:
        _, fine = rho[ns]
        ax_b.axhline((-1) ** ns / (ns + 1), color="0.75", lw=0.4)
        ax_b.plot(-H_LAM_FINE, fine, color=COLOR_RHO, lw=LW_RHO, ls=DASH_RHO[ns])
    ax_b.set_xlim(1e-1, 1e6)
    ax_b.set_xticks([1e0, 1e2, 1e4, 1e6])
    ax_b.xaxis.set_minor_locator(mticker.NullLocator())
    ax_b.set_ylim(-0.58, 1.06)
    ax_b.yaxis.tick_right()
    ax_b.set_yticks([1.0] + [(-1) ** ns / (ns + 1) for ns in NS_B])
    ax_b.set_yticklabels(["$1$"] + [("$-" if ns % 2 else "$") + f"1/{ns + 1}$" for ns in NS_B])
    ax_b.yaxis.set_minor_locator(mticker.NullLocator())
    ax_b.annotate("Stability function", xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, 2.5),
                  textcoords="offset points", ha="left", va="bottom", fontsize=PAPER["fs_title"])
    ax_b.legend(handles=[Line2D([], [], color=COLOR_RHO, lw=LW_RHO, ls=DASH_RHO[ns], label=rf"$N_s = {ns}$")
                         for ns in NS_B],
                loc="upper right", ncol=1, frameon=False, fontsize=FS_INSET, handlelength=2.4,
                handletextpad=0.4, borderaxespad=0.3, labelspacing=0.15)

    for x, text in ((margin_l + panel_w / 2.0, "$t$"),
                    (margin_l + panel_w + gap + panel_w / 2.0, r"$-h\lambda$")):
        figure.text(x / fig_w, (legend_h + 6.0 * PT) / fig_h, text, ha="center", va="bottom",
                    fontsize=PAPER["fs_label"])
    for x, text in ((4.0 * PT, r"$|\tilde x_k - x(t_k)|$"), (margin_l + panel_w + 4.0 * PT, r"$\rho(h\lambda)$")):
        figure.text(x / fig_w, (y0 + panel_h / 2.0) / fig_h, text, ha="left", va="center", rotation="vertical",
                    fontsize=PAPER["fs_label"])
    handles = [Line2D([], [], color=bg.COLOR[m], lw=LW, ms=PAPER["ms"], label=bg.LABEL[m], **bg.STYLE[m])
               for m in bg.METHODS]
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                  handletextpad=0.4, columnspacing=1.4, fontsize=PAPER["fs_legend"],
                  bbox_to_anchor=(0.5, 0.0))

    os.makedirs(os.path.dirname(FIGURE), exist_ok=True)
    figure.savefig(FIGURE)
    print(f"\n-> {os.path.relpath(FIGURE, HERE)}: {fig_w / PT:.0f} x {fig_h / PT:.1f} pt, panels "
          f"{panel_w / PT:.1f} x {panel_h / PT:.1f} pt; include at \\columnwidth with no scaling")
    report_layout(figure, (ax_a, ax_b))
    plt.close(figure)


def report_layout(figure, axes):
    """Measured from the text extents of the saved figure: any text, legends included, that leaves
    the figure or overlaps other text."""
    renderer = figure.canvas.get_renderer()
    items = [(t.get_text(), t) for t in figure.texts]
    for ax in axes:
        items += [(t.get_text(), t) for t in ax.get_children() if isinstance(t, Text)]
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            items += [(t.get_text(), t) for loc, t in zip(axis.get_majorticklocs(),
                                                          axis.get_majorticklabels())
                      if lo <= loc <= hi]
        if ax.get_legend() is not None:
            items.append(("panel legend", ax.get_legend()))
    items += [("legend", lg) for lg in figure.legends]
    boxes = [(s, t.get_window_extent(renderer)) for s, t in items if t.get_visible() and s.strip()]
    fb, problems = figure.bbox, []
    for s, b in boxes:
        if b.x0 < fb.x0 - 0.5 or b.x1 > fb.x1 + 0.5 or b.y0 < fb.y0 - 0.5 or b.y1 > fb.y1 + 0.5:
            problems.append(f"outside the figure: {s!r}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                problems.append(f"overlap: {boxes[i][0]!r} / {boxes[j][0]!r}")
    print("layout: " + ("no text outside the figure, no text overlapping" if not problems
                        else "; ".join(problems)))


def ensure_acados_env():
    """libacados has no rpath, so acados/lib must be on LD_LIBRARY_PATH when the process starts;
    if it is not, run this script again with it added."""
    import acados_template
    root = os.environ.get("ACADOS_SOURCE_DIR") or os.path.abspath(os.path.join(
        os.path.dirname(acados_template.__file__), os.pardir, os.pardir, os.pardir))
    lib = os.path.join(root, "lib")
    paths = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    if os.path.realpath(lib) in {os.path.realpath(p) for p in paths} \
            or os.environ.get("PROTHERO_ROBINSON_REEXEC"):
        return
    env = dict(os.environ, ACADOS_SOURCE_DIR=root, PROTHERO_ROBINSON_REEXEC="1",
               LD_LIBRARY_PATH=os.pathsep.join([lib] + paths))
    os.execve(sys.executable, [sys.executable, os.path.abspath(__file__)] + sys.argv[1:], env)


def main():
    ensure_acados_env()
    os.makedirs(BUILD_DIR, exist_ok=True)
    t, err = run_a()
    rho = run_b()
    draw(t, err, rho)


if __name__ == "__main__":
    raise SystemExit(main())
