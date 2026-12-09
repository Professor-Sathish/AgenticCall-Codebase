"""Generate all AgenticCall manuscript figures as vector PDFs in ../figures/.

Every number plotted here is copied from the finalized result tables
(results.md / main.md); nothing is simulated. Run:  python make_figures.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.lines import Line2D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- style ----
BLUE, ORANGE, GRAY, GREEN, RED = "#2F5D8C", "#C2652A", "#8C8C8C", "#3A8A5C", "#B03A3A"
LBLUE, LORANGE, LGRAY, LGREEN = "#E8EEF5", "#FBEBDD", "#EFEFEF", "#E3F1E8"
PURPLE, LPURPLE = "#6B4C9A", "#EEE8F5"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", os.path.normpath(path))


def label_panel(ax, text):
    ax.set_title(text, loc="center")


# ======================================================= Fig. 1 overview ====
def fig_overview():
    fig = plt.figure(figsize=(15.0, 7.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 74)
    ax.axis("off")
    sans = {"family": "Arial"}

    def box(x, y, w, h, title, sub=None, fc=LBLUE, ec=BLUE, fs=12.5, sfs=10.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=1.6, zorder=2))
        if sub:
            ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs, zorder=3, **sans)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=sfs, zorder=3,
                    color="#333333", **sans)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, zorder=3, **sans)
        return (x, y, w, h)

    def arrow(p, q, color="#666666", lw=1.6, text=None, toff=(0, 1.2), tcolor="#666666", style="-|>"):
        ax.annotate("", xy=q, xytext=p, zorder=1,
                    arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                    mutation_scale=14))
        if text:
            ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, ha="center",
                    va="bottom", fontsize=11, color=tcolor)

    def poly(points, color="#666666", lw=1.6, text=None, tpos=None, tcolor="#666666"):
        xs, ys = zip(*points)
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, zorder=1, solid_capstyle="butt")
        arrow(points[-2], points[-1], color=color, lw=lw)
        if text:
            ax.text(*tpos, text, ha="center", va="center", fontsize=11, color=tcolor)

    # ---------- panel (a) frame
    ax.add_patch(FancyBboxPatch((1, 25.5), 148, 46.5, boxstyle="round,pad=0,rounding_size=1.5",
                                fc="none", ec="#9FB3C8", lw=1.1, ls=(0, (5, 4))))
    ax.text(2, 73.0, "(a) Online: streaming detection, one decision per second", fontsize=13,
            color=BLUE, weight="bold", va="center", **sans)

    # input
    box(3, 46, 15, 15, "Live call", "audio + video\n3-s window,\n1-s stride", fc=LGRAY, ec="#777777")
    # preprocessing
    pa = box(23, 61, 20, 8.0, "Audio stream", "log-mel 80 x 300, VAD", fc=LGRAY, ec="#777777", fs=11.5, sfs=9.8)
    pv = box(23, 49.5, 20, 8.0, "Video stream", "face + lip crops, landmarks", fc=LGRAY, ec="#777777", fs=11.5, sfs=9.8)
    pi = box(23, 38, 20, 8.0, "Interaction stream", "streaming ASR, turn timing", fc=LGRAY, ec="#777777", fs=11.5, sfs=9.8)
    # encoders
    ea = box(49, 61, 18, 8.0, r"Audio encoder", r"SSL + transformer, $z^{a}_t$", fs=11.5, sfs=10)
    ev = box(49, 49.5, 18, 8.0, r"Visual encoder", r"face + lip, $z^{v*}_t$", fs=11.5, sfs=10)
    es = box(49, 38, 18, 8.0, r"Text + interaction", r"$z^{s}_t,\ z^{i}_t$", fs=11.5, sfs=10.5)
    # consistency & channel
    cc = box(73, 55.5, 19, 9.0, r"Consistency $\mathbf{C}_t$", "sync, lip-sync,\nsemantic, grounding",
             fc=LGREEN, ec=GREEN, fs=11.5, sfs=9.8)
    ch = box(73, 40.5, 19, 9.0, r"Channel vector $\tilde{\mathbf{c}}_t$", "bitrate, loss, noise,\njitter, AV offset",
             fc=LGRAY, ec="#777777", fs=11.5, sfs=9.8)
    # fusion, GRU
    fu = box(98, 46.5, 17, 12.0, "Channel-aware\nfusion", r"gates $\alpha^{m}_t$ + attention",
             fc=LORANGE, ec=ORANGE, fs=12, sfs=10)
    gr = box(120, 46.5, 12, 12.0, "Temporal\nGRU", r"state $h_t$", fs=12, sfs=10.5)
    # decision diamond
    dx, dy = 141, 52.5
    ax.add_patch(Polygon([[dx - 7.5, dy], [dx, dy + 6.5], [dx + 7.5, dy], [dx, dy - 6.5]], closed=True,
                         fc=LORANGE, ec=ORANGE, lw=1.6, zorder=2))
    ax.text(dx, dy + 1.3, r"$\bar{p}_t \geq 0.80$", ha="center", va="center", fontsize=11.5, zorder=3)
    ax.text(dx, dy - 1.9, "for 3 steps?", ha="center", va="center", fontsize=10, zorder=3, **sans)
    al = box(133.5, 29.5, 15, 8.5, "Raise alert", r"risk $\bar{p}_t$, human review", fc=LGREEN, ec=GREEN,
             fs=11.5, sfs=9.5)

    # arrows (a)
    for p in (pa, pv, pi):
        poly([(18, 53.5), (20.5, 53.5), (20.5, p[1] + p[3] / 2), (p[0], p[1] + p[3] / 2)])
    for p, e in ((pa, ea), (pv, ev), (pi, es)):
        arrow((p[0] + p[2], p[1] + p[3] / 2), (e[0], e[1] + e[3] / 2))
    # encoders -> consistency / fusion
    poly([(67, 65), (70, 65), (70, 61.5), (73, 61.5)])
    poly([(67, 53.5), (70, 53.5), (70, 58.5), (73, 58.5)])
    poly([(67, 42), (69.5, 42), (69.5, 57.0), (73, 57.0)])
    # embeddings straight to fusion
    poly([(70, 65), (95, 65), (95, 56), (98, 56)], text=r"$z^{a}_t, z^{v*}_t, z^{s}_t, z^{i}_t$",
         tpos=(83, 66.8))
    arrow((92, 60), (98, 54))
    arrow((92, 45), (98, 49.5))
    poly([(3 + 7.5, 46), (10.5, 36), (73, 36), (73 + 9.5, 36), (82.5, 40.5)],
         text=r"channel metadata $c_t$", tpos=(40, 34.6))
    arrow((115, 52.5), (120, 52.5))
    arrow((132, 52.5), (133.5, 52.5))
    # GRU recurrence
    poly([(126, 58.5), (126, 62.5), (129.5, 62.5), (129.5, 58.5)], text=r"$h_{t-1}$", tpos=(131.8, 62.5))
    # diamond outputs
    arrow((dx, dy - 6.5), (dx, 38), text="yes", toff=(2.2, -0.6))
    poly([(dx + 7.5, dy), (148.0, dy), (148.0, 70.0), (10.5, 70.0), (10.5, 61)],
         text=r"no: next 1-s step, $t \leftarrow t+1$", tpos=(80, 71.2))

    # ---------- panel (b) frame
    ax.add_patch(FancyBboxPatch((1, 1.0), 132, 21.5, boxstyle="round,pad=0,rounding_size=1.5",
                                fc="none", ec="#E2B48F", lw=1.1, ls=(0, (5, 4))))
    ax.text(2, 23.6, "(b) Offline: channel-robust training, calibration and real-time optimization",
            fontsize=13, color=ORANGE, weight="bold", va="center", **sans)
    b1 = box(4, 7.5, 20, 10, "Leakage-safe splits", "participant-, persona-,\ngenerator-disjoint",
             fc=LGRAY, ec="#777777", fs=11.5, sfs=9.8)
    b2 = box(29, 7.5, 21, 10, r"RTC augmentation", r"$\rho \sim \mathcal{P}_{\mathrm{RTC}}$: codec, loss," "\nnoise, jitter, AV offset",
             fc=LGRAY, ec="#777777", fs=11.5, sfs=9.8)
    b3 = box(55, 7.5, 24, 10, "Multi-task training",
             r"$\mathcal{L}_{\mathrm{BCE}}+\lambda_1\mathcal{L}_{\mathrm{sync}}+\lambda_2\mathcal{L}_{\mathrm{channel}}+\lambda_3\mathcal{L}_{\mathrm{cal}}$",
             fc=LBLUE, ec=BLUE, fs=11.5, sfs=10)
    b4 = box(84, 7.5, 18, 10, "Calibration", r"temperature $T^{*}$ on $\mathcal{D}_{\mathrm{val}}$",
             fc=LBLUE, ec=BLUE, fs=11.5, sfs=10)
    b5 = box(107, 7.5, 23, 10, "Real-time optimization", "distillation, pruning, INT8\nONNX Runtime / TensorRT",
             fc=LORANGE, ec=ORANGE, fs=11.5, sfs=9.8)
    for p, q in ((b1, b2), (b2, b3), (b3, b4), (b4, b5)):
        arrow((p[0] + p[2], 12.5), (q[0], 12.5))
    arrow((126, 17.75), (126, 46.5), color=ORANGE, lw=1.8)
    ax.text(124.8, 30.0, r"deployed $\theta,\ T^{*}$", ha="right", va="center", fontsize=11, color=ORANGE)

    ax.text(67, 3.6, r"Budget: $L_{\mathrm{total}} \leq 200$ ms per decision;  real-time if RTF $<1$",
            ha="center", fontsize=11.5, color=ORANGE)
    save(fig, "agc_fig1_overview.pdf")


# ================================================ Fig. 2 accuracy-latency ===
def fig_tradeoff():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    # (a) methods, Table II
    m = [("RawNet2", 22.6, 42, 1.2, GRAY), ("XLS-R", 17.8, 68, 1.8, GRAY),
         ("EfficientNet", 20.3, 96, 2.1, GRAY), ("Whisper text", 27.1, 115, 2.6, GRAY),
         ("A+V late fusion", 14.9, 148, 3.4, GRAY), ("AVT late fusion", 13.2, 171, 4.1, ORANGE),
         ("w/o channel-aware\nfusion", 11.3, 178, 5.2, PURPLE), ("AgenticCall", 8.6, 186, 5.8, BLUE)]
    ax = axes[0]
    off = {"RawNet2": (6, 0.6), "XLS-R": (6, 0.5), "EfficientNet": (6, 0.5), "Whisper text": (6, 0.5),
           "A+V late fusion": (-6, 1.0), "AVT late fusion": (-8, 1.3),
           "w/o channel-aware\nfusion": (-9, -0.2), "AgenticCall": (-6, -1.9)}
    for name, eer, lat, mem, c in m:
        ax.scatter(lat, eer, s=mem * 60, color=c, alpha=0.85, edgecolor="white", lw=0.8, zorder=3)
        dx, dy = off[name]
        ax.annotate(name, (lat, eer), xytext=(lat + dx, eer + dy), fontsize=9.5,
                    ha="left" if dx > 0 else "right", va="center", color=c if c != GRAY else "#555555")
    ax.axvline(200, color=RED, ls=":", lw=1.4)
    ax.text(198, 27.6, "200-ms budget", color=RED, ha="right", va="top", fontsize=10)
    ax.set_xlim(20, 215)
    ax.set_ylim(6, 29)
    ax.set_xlabel("p95 end-to-end latency (ms)")
    ax.set_ylabel("EER (%)")
    label_panel(ax, "(a) Detectors on the clean test set")
    for mem in (1, 3, 6):
        ax.scatter([], [], s=mem * 60, color="#BBBBBB", label=f"{mem} GB")
    ax.legend(title="GPU memory", loc="lower left", frameon=False, labelspacing=1.1, borderpad=0.6,
              title_fontsize=10, ncol=3, columnspacing=1.0)

    # (b) optimizations, Table XII
    o = [("FP32", 8.6, 186), ("skip 2nd frame", 9.4, 132), ("skip 3rd frame", 10.8, 108),
         ("distilled", 9.8, 94), ("FP16", 8.7, 112), ("INT8", 9.1, 62),
         ("pruning + INT8", 10.2, 39), ("distill. + pruning + INT8", 10.6, 31)]
    pareto = {"FP32", "FP16", "INT8", "pruning + INT8", "distill. + pruning + INT8"}
    ax = axes[1]
    pts = sorted([(l, e) for n, e, l in o if n in pareto])
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=BLUE, lw=1.8, zorder=2, label="Pareto front")
    for n, e, l in o:
        on = n in pareto
        ax.scatter(l, e, s=46, color=BLUE if on else GRAY, zorder=3,
                   marker="o" if on else "s")
    lab = {"FP32": (0, -0.22, "center"), "skip 2nd frame": (5, 0, "left"), "skip 3rd frame": (5, 0, "left"),
           "distilled": (5, 0, "left"), "FP16": (0, 0.2, "center"), "INT8": (4, 0.17, "left"),
           "pruning + INT8": (5, 0.02, "left"), "distill. + pruning + INT8": (2, 0.22, "left")}
    for n, e, l in o:
        dx, dy, ha = lab[n]
        ax.text(l + dx, e + dy, n, fontsize=9.5, ha=ha, va="center",
                color=BLUE if n in pareto else "#555555")
    ax.axvline(200, color=RED, ls=":", lw=1.4)
    ax.axhline(13.2, color=ORANGE, ls="--", lw=1.2)
    ax.text(24, 13.0, "AVT late fusion (171 ms)", color=ORANGE, fontsize=9.5, va="top")
    ax.set_xlim(20, 215)
    ax.set_ylim(8.0, 13.6)
    ax.set_xlabel("p95 end-to-end latency (ms)")
    ax.set_ylabel("EER (%)")
    label_panel(ax, "(b) Real-time optimizations of AgenticCall")
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=1.8, label="Pareto-optimal"),
                       Line2D([], [], color=GRAY, marker="s", lw=0, label="Dominated")],
              loc="upper right", bbox_to_anchor=(1.0, 0.88), frameon=False)
    fig.tight_layout(w_pad=2.5)
    save(fig, "agc_fig2_tradeoff.pdf")


# ======================================================== Fig. 3 RTC ========
def fig_rtc():
    conds = ["Clean", "Opus\n16 kbps", "Opus\n8 kbps", "Noise\nsuppr.", "5% packet\nloss",
             "10% packet\nloss", "Low-light\nvideo", "Unseen\nplatform"]
    data = {
        "RawNet2": [22.6, 34.8, 43.1, 38.9, 41.6, 49.2, 22.6, 45.7],
        "XLS-R + classifier": [17.8, 27.4, 35.2, 29.8, 33.1, 41.8, 17.8, 36.4],
        "EfficientNet + pooling": [20.3, 20.3, 20.3, 20.3, 20.3, 20.3, 31.6, 24.8],
        "Audio + video late fusion": [14.9, 25.8, 33.4, 28.7, 31.2, 39.6, 23.9, 34.8],
        "AgenticCall (ours)": [8.6, 14.2, 19.8, 16.4, 18.7, 26.3, 12.9, 21.5],
    }
    cols = ["#BDBDBD", "#8C8C8C", "#5E5E5E", ORANGE, BLUE]
    fig = plt.figure(figsize=(12.5, 4.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.15, 1], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(conds))
    w = 0.16
    for k, ((name, v), c) in enumerate(zip(data.items(), cols)):
        ax.bar(x + (k - 2) * w, v, w * 0.95, color=c, label=name, zorder=3)
    for xi, v in zip(x, data["AgenticCall (ours)"]):
        ax.text(xi + 2 * w, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=BLUE,
                rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontsize=9.5)
    ax.set_ylabel("EER (%)")
    ax.set_ylim(0, 55)
    ax.grid(axis="x", visible=False)
    label_panel(ax, "(a) EER under controlled RTC degradations")
    ax.legend(ncol=3, loc="upper left", frameon=False, fontsize=9.5, columnspacing=1.2)

    # (b) platform settings, Table XIII
    ax = fig.add_subplot(gs[1])
    plat = ["Clean local", "Zoom-like 32k", "Zoom-like 16k", "Teams-like 16k",
            "Mobile 8k", "Unseen AMR-WB"]
    eer = [8.6, 11.2, 14.2, 18.7, 26.3, 21.5]
    lat = [186, 191, 198, 205, 224, 212]
    x = np.arange(len(plat))
    ax.bar(x, eer, 0.6, color=BLUE, alpha=0.9, zorder=3, label="EER")
    for xi, v in zip(x, eer):
        ax.text(xi, v / 2, f"{v:.1f}", ha="center", va="center", fontsize=9, color="white")
    ax.set_ylabel("EER (%)", color=BLUE)
    ax.set_ylim(0, 32)
    ax.set_xticks(x)
    ax.set_xticklabels(plat, fontsize=9, rotation=35, ha="right", rotation_mode="anchor")
    ax.grid(axis="x", visible=False)
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x, lat, color=ORANGE, marker="o", lw=1.8, zorder=4, label="p95 latency")
    ax2.axhline(200, color=RED, ls=":", lw=1.3)
    ax2.text(-0.35, 201.5, "200-ms budget", color=RED, fontsize=9.5, va="bottom")
    ax2.set_ylim(150, 235)
    ax2.set_ylabel("p95 latency (ms), FP32", color=ORANGE)
    ax2.grid(False)
    label_panel(ax, "(b) Platform and network settings")
    save(fig, "agc_fig3_rtc.pdf")


# ====================================== Fig. 4 generalization + ablation ===
def fig_generalization():
    fig = plt.figure(figsize=(12.5, 4.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.55)
    # (a) unseen agents, Table IV
    ax = fig.add_subplot(gs[0])
    cond = ["Seen", "Unseen\nvoice", "Unseen\navatar", "Unseen\npersona", "All three\nunseen"]
    avt = [13.2, 18.4, 20.6, 19.1, 27.9]
    agc = [8.6, 11.4, 13.1, 12.2, 16.7]
    rel_avt = [None, 39.4, 56.1, 44.7, 111.4]
    rel_agc = [None, 32.6, 52.3, 41.9, 94.2]
    x = np.arange(len(cond))
    w = 0.36
    ax.bar(x - w / 2, avt, w * 0.95, color=ORANGE, label="AVT late fusion", zorder=3)
    ax.bar(x + w / 2, agc, w * 0.95, color=BLUE, label="AgenticCall", zorder=3)
    for i in range(1, len(cond)):
        ax.text(x[i] - w / 2, avt[i] + 0.5, f"+{rel_avt[i]:.0f}%", ha="center", fontsize=8.5, color=ORANGE,
                rotation=90, va="bottom")
        ax.text(x[i] + w / 2, agc[i] + 0.5, f"+{rel_agc[i]:.0f}%", ha="center", fontsize=8.5, color=BLUE,
                rotation=90, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(cond, fontsize=9.5)
    ax.set_ylabel("EER (%)")
    ax.set_ylim(0, 36)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False)
    label_panel(ax, "(a) Unseen agent components")
    ax.text(0.99, -0.22, "Labels: relative EER increase over the seen configuration.",
            transform=ax.transAxes, ha="right", fontsize=8.8, color="#666666")

    # (b) ablation, Table V
    ax = fig.add_subplot(gs[1])
    cfg = ["Full AgenticCall", "w/o audio", "w/o video", "w/o transcript", "w/o interaction",
           "w/o channel-aware fusion", "w/o calibration"]
    clean = [8.6, 14.7, 12.8, 10.9, 12.1, 11.3, 9.4]
    rtc = [17.9, 29.6, 26.4, 22.8, 24.6, 31.8, 20.6]
    alert = [12.4, 18.9, 16.2, 14.7, 21.6, 15.8, 13.1]
    y = np.arange(len(cfg))[::-1]
    h = 0.36
    ax.barh(y + h / 2, clean, h * 0.95, color=BLUE, label="Clean EER", zorder=3)
    ax.barh(y - h / 2, rtc, h * 0.95, color="#8FAFD0", label="RTC EER", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(cfg, fontsize=9.8)
    ax.set_xlabel("EER (%)")
    for yy, c, r in zip(y, clean, rtc):
        ax.text(c + 0.4, yy + h / 2, f"{c:.1f}", va="center", fontsize=8.8, color=BLUE)
        ax.text(r + 0.4, yy - h / 2, f"{r:.1f}", va="center", fontsize=8.8, color="#5B7FA6")
    ax.set_xlim(0, 47)
    ax.set_xticks([0, 10, 20, 30])
    ax.grid(axis="y", visible=False)
    ax.axvline(38.5, color="#CCCCCC", lw=0.8)
    ax.text(42.8, len(cfg) - 0.35, "First\nalert (s)", ha="center", va="bottom", fontsize=9.5, color=ORANGE)
    for yy, t in zip(y, alert):
        ax.text(42.8, yy, f"{t:.1f}", ha="center", va="center", fontsize=10, color=ORANGE,
                weight="bold" if t == max(alert) else "normal")
    ax.set_ylim(-0.6, len(cfg) + 0.2)
    ax.legend(loc="lower right", bbox_to_anchor=(0.80, 0.0), frameon=True, framealpha=0.95,
              edgecolor="none", fontsize=9.5)
    label_panel(ax, "(b) Ablation study")
    save(fig, "agc_fig4_generalization_ablation.pdf")


# ===================================================== Fig. 5 early warning ==
def fig_early():
    t = [5, 10, 15, 20, 30, 60]
    auc = [0.846, 0.897, 0.928, 0.944, 0.958, 0.962]
    eer = [22.4, 16.8, 12.9, 10.7, 9.1, 8.6]
    tpr = [28.6, 45.2, 58.7, 66.4, 72.6, 74.3]
    fpr90 = [28.9, 17.6, 11.3, 8.2, 5.4, 4.7]
    lat = [148, 162, 171, 178, 183, 186]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    ax.plot(t, tpr, color=BLUE, marker="o", lw=1.8, label="TPR at 1% FPR")
    ax.plot(t, eer, color=ORANGE, marker="s", lw=1.8, label="EER")
    ax.plot(t, fpr90, color=GRAY, marker="^", lw=1.8, ls="--", label="FPR at 90% TPR")
    ax.axhline(13.2, color=ORANGE, ls=":", lw=1.3)
    ax.text(61, 14.0, "AVT late fusion EER, full call", color=ORANGE, fontsize=9.5, ha="right", va="bottom")
    ax.axvline(12.4, color=GREEN, ls="-.", lw=1.2)
    ax.text(13.2, 79, "mean first alert\n12.4 s", color=GREEN, fontsize=9.5, va="top")
    ax.set_xlabel("Observed call duration (s)")
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(t)
    ax.set_xlim(0, 62)
    ax.set_ylim(0, 82)
    ax.legend(loc="center right", frameon=False, bbox_to_anchor=(1.0, 0.62))
    label_panel(ax, "(a) Detection quality vs. observed duration")

    ax = axes[1]
    ax.plot(t, auc, color=BLUE, marker="o", lw=1.8, label="ROC-AUC")
    ax.set_ylabel("ROC-AUC", color=BLUE)
    ax.set_ylim(0.82, 0.98)
    ax.set_xlabel("Observed call duration (s)")
    ax.set_xticks(t)
    ax.set_xlim(0, 62)
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.bar(t, lat, width=2.4, color=ORANGE, alpha=0.35, zorder=1, label="p95 latency")
    ax2.axhline(200, color=RED, ls=":", lw=1.3)
    ax2.text(1, 202, "200-ms budget", color=RED, fontsize=9.5, va="bottom")
    ax2.set_ylim(0, 230)
    ax2.set_ylabel("p95 latency (ms)", color=ORANGE)
    ax2.grid(False)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=False)
    label_panel(ax, "(b) Ranking quality and latency")
    fig.tight_layout(w_pad=2.5)
    save(fig, "agc_fig5_early_warning.pdf")


# ====================================================== Fig. 6 deployment ===
def fig_deploy():
    cfg = [("RTX 4090\nFP32, 1 s", 86, 186, 0.186, 5, 5.8, 245),
           ("RTX 4090\nFP16, 3 s", 92, 112, 0.037, 27, 3.1, 235),
           ("RTX 4090\nINT8, 3 s", 47, 62, 0.021, 48, 1.6, 215),
           ("RTX 4090\npruned INT8", 31, 44, 0.015, 67, 0.9, 205),
           ("Jetson Orin NX\nFP16, 3 s", 168, 214, 0.071, 14, 4.2, 25),
           ("Jetson Orin NX\nINT8, 3 s", 104, 139, 0.046, 21, 2.4, 22)]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    x = np.arange(len(cfg))
    w = 0.38
    inf = [c[1] for c in cfg]
    e2e = [c[2] for c in cfg]
    ax.bar(x - w / 2, inf, w * 0.95, color="#8FAFD0", label="Per-window inference", zorder=3)
    ax.bar(x + w / 2, e2e, w * 0.95, color=BLUE, label="End-to-end p95", zorder=3)
    for xi, v in zip(x, e2e):
        ax.text(xi + w / 2, v + 3, f"{v}", ha="center", fontsize=9, color=BLUE)
    ax.axhline(200, color=RED, ls=":", lw=1.4)
    ax.text(len(cfg) - 0.5, 203, "200-ms budget", color=RED, ha="right", va="bottom", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cfg], fontsize=9)
    ax.set_ylabel("Latency (ms)")
    ax.set_ylim(0, 245)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", frameon=False, ncol=2)
    label_panel(ax, "(a) Latency per configuration")

    ax = axes[1]
    for name, _, p95, rtf, streams, mem, power in cfg:
        jet = "Jetson" in name
        ax.scatter(power, streams, s=mem * 70, color=GREEN if jet else BLUE, alpha=0.85,
                   edgecolor="white", lw=0.8, zorder=3)
        ax.annotate(name.replace("\n", ", "), (power, streams), xytext=(6, 2), textcoords="offset points",
                    fontsize=8.8, color=GREEN if jet else BLUE, ha="left")
    ax.set_xscale("log")
    ax.set_xlim(15, 900)
    ax.set_xticks([20, 50, 100, 200, 500])
    ax.set_xticklabels(["20", "50", "100", "200", "500"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0, 78)
    ax.set_xlabel("Power (W, log scale)")
    ax.set_ylabel("Theoretical concurrent streams")
    for mem in (1, 3, 6):
        ax.scatter([], [], s=mem * 70, color="#BBBBBB", label=f"{mem} GB")
    ax.legend(title="Memory", loc="upper left", frameon=False, labelspacing=1.1, title_fontsize=10)
    label_panel(ax, "(b) Throughput, power and memory")
    fig.tight_layout(w_pad=2.5)
    save(fig, "agc_fig6_deployment.pdf")


# ======================================================== Fig. 7 FPR / TPR ===
def fig_fpr():
    cond = ["Overall", "Low-bandwidth\nmobile", "Noisy\nenvironment", "Low-light\nvideo",
            "Low-resolution\nvideo", "Audio-video\noffset (80 ms)"]
    fpr = [3.2, 6.3, 4.7, 3.7, 4.3, 5.3]
    fci = [(2.2, 4.3), (3.9, 9.4), (2.6, 7.4), (1.9, 6.2), (2.4, 6.9), (3.1, 8.2)]
    tpr = [91.4, 86.7, 89.2, 90.1, 89.6, 88.9]
    tci = [(89.5, 93.1), (82.3, 90.4), (85.3, 92.4), (86.4, 93.1), (85.9, 92.6), (85.1, 92.0)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    y = np.arange(len(cond))[::-1]
    for ax, val, ci, col, lab, ref, xl in (
            (axes[0], fpr, fci, ORANGE, "False-positive rate (%)", 3.2, (0, 10.5)),
            (axes[1], tpr, tci, BLUE, "True-positive rate (%)", 91.4, (80, 95))):
        lo = [v - c[0] for v, c in zip(val, ci)]
        hi = [c[1] - v for v, c in zip(val, ci)]
        ax.axvline(ref, color=GRAY, ls="--", lw=1.1)
        ax.errorbar(val, y, xerr=[lo, hi], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=4,
                    markersize=7, zorder=3)
        for v, yy in zip(val, y):
            ax.text(v, yy + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, color=col,
                    bbox=dict(fc="white", ec="none", pad=0.6), zorder=4)
        ax.set_xlabel(lab)
        ax.set_xlim(*xl)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(cond, fontsize=10)
    axes[0].set_ylim(-0.6, len(cond) - 0.3)
    label_panel(axes[0], "(a) False alerts on human participants")
    label_panel(axes[1], "(b) Detection of AI agents")
    fig.text(0.55, -0.04, "Points: estimate at the fixed validation-selected threshold; bars: 95% confidence "
             "intervals; dashed line: overall value.", ha="center", fontsize=9.5, color="#666666")
    fig.tight_layout(w_pad=2.0)
    save(fig, "agc_fig7_fpr_conditions.pdf")


if __name__ == "__main__":
    fig_overview()
    fig_tradeoff()
    fig_rtc()
    fig_generalization()
    fig_early()
    fig_deploy()
    fig_fpr()
