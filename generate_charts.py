"""
Generate clean, high-DPI charts from measured benchmark_results.json
for the Theme 9 (CSR SpMV) PowerPoint slides.
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(__file__)
with open(os.path.join(BASE_DIR, "benchmark_results.json"), "r", encoding="utf-8") as f:
    data = json.load(f)

results = data["results"]
short_labels = [
    "Short\n(8 nnz/row)",
    "Medium\n(64 nnz/row)",
    "Long\n(512 nnz/row)",
    "Very Long\n(2048 nnz/row)",
    "Skewed\n(Hubs 4096)",
]

scalar_ms = [r["scalar_ms"] for r in results]
vector_ms = [r["vector_ms"] for r in results]
cpu_ms = [r["cpu_ms"] for r in results]
scalar_gbs = [r["scalar_gbs"] for r in results]
vector_gbs = [r["vector_gbs"] for r in results]
scalar_gf = [r["scalar_gflops"] for r in results]
vector_gf = [r["vector_gflops"] for r in results]
speedups = [r["vector_vs_scalar_speedup"] for r in results]

# Consistent color palette matching dark-navy / slate / teal / coral academic theme
NAVY = "#1B365D"
BLUE = "#2E6F9E"
TEAL = "#0D9488"
CORAL = "#E05A47"
GRAY = "#64748B"
BG = "#FFFFFF"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Calibri", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
})


# ---------------------------------------------------------------------------
# Chart 1 (CP 2): Scalar CSR Kernel Time & CPU Speedup
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.0, 3.2), dpi=300)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

x = np.arange(len(short_labels))
bars = ax.bar(x, scalar_ms, width=0.52, color=BLUE, edgecolor="#1E4E75", linewidth=0.8, zorder=3)
ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for b, ms, cms in zip(bars, scalar_ms, cpu_ms):
    sp_cpu = cms / ms
    ax.text(
        b.get_x() + b.get_width() / 2,
        b.get_height() + 0.05,
        f"{ms:.3f} ms\n({sp_cpu:.0f}x vs CPU)",
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color="#1E293B",
    )

ax.set_xticks(x)
ax.set_xticklabels(short_labels, fontsize=8, color="#1E293B")
ax.set_ylabel("Kernel Time (ms) — lower is better", fontsize=8.5, color="#334155", fontweight="bold")
ax.set_ylim(0, max(scalar_ms) * 1.28)
ax.set_title("Scalar CSR Kernel Latency (CUDA Events, RTX 3050)", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "chart_cp2_scalar.png"), dpi=300)
plt.close()


# ---------------------------------------------------------------------------
# Chart 2 (CP 3): Scalar vs Vector CSR Time Comparison
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=300)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

w = 0.36
b1 = ax.bar(x - w / 2, scalar_ms, width=w, label="Scalar CSR (1 thread/row)", color=BLUE, zorder=3)
b2 = ax.bar(x + w / 2, vector_ms, width=w, label="Vector CSR (1 warp/row)", color=TEAL, zorder=3)
ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for i, (s, v, sp) in enumerate(zip(scalar_ms, vector_ms, speedups)):
    top = max(s, v)
    tag = f"{sp:.2f}x" if sp >= 1.0 else f"{sp:.2f}x\n(slower)"
    tag_col = "#0F766E" if sp >= 1.0 else CORAL
    ax.text(x[i], top + 0.06, tag, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=tag_col)

ax.set_xticks(x)
ax.set_xticklabels(short_labels, fontsize=8, color="#1E293B")
ax.set_ylabel("Avg Kernel Time (ms)", fontsize=8.5, color="#334155", fontweight="bold")
ax.set_ylim(0, max(scalar_ms) * 1.25)
ax.set_title("Scalar vs. Vector CSR Execution Time", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "chart_cp3_comparison.png"), dpi=300)
plt.close()


# ---------------------------------------------------------------------------
# Chart 3 (CP 4): Bandwidth (GB/s) & Compute (GFLOP/s) Dual Chart
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 2.55), dpi=300)
fig.patch.set_facecolor(BG)

for ax in (ax1, ax2):
    ax.set_facecolor(BG)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# Bandwidth subplot
ax1.bar(x - w / 2, scalar_gbs, width=w, label="Scalar CSR", color=BLUE, zorder=3)
ax1.bar(x + w / 2, vector_gbs, width=w, label="Vector CSR", color=TEAL, zorder=3)
for i, (s, v) in enumerate(zip(scalar_gbs, vector_gbs)):
    ax1.text(x[i] - w / 2, s + 4, f"{s:.0f}", ha="center", va="bottom", fontsize=7, color="#1E293B", fontweight="bold")
    ax1.text(x[i] + w / 2, v + 4, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color="#0F766E", fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(["Short\n(8)", "Med\n(64)", "Long\n(512)", "VLong\n(2048)", "Skewed\n(Hubs)"], fontsize=7.8)
ax1.set_ylabel("Effective Bandwidth (GB/s)", fontsize=8.2, fontweight="bold", color="#334155")
ax1.set_ylim(0, max(vector_gbs) * 1.18)
ax1.set_title("Effective Memory Bandwidth (GB/s)", fontsize=9, fontweight="bold", color=NAVY)
ax1.legend(frameon=False, fontsize=7.8, loc="upper left")

# GFLOP/s subplot
ax2.bar(x - w / 2, scalar_gf, width=w, label="Scalar CSR", color=BLUE, zorder=3)
ax2.bar(x + w / 2, vector_gf, width=w, label="Vector CSR", color=TEAL, zorder=3)
for i, (s, v) in enumerate(zip(scalar_gf, vector_gf)):
    ax2.text(x[i] - w / 2, s + 0.8, f"{s:.1f}", ha="center", va="bottom", fontsize=7, color="#1E293B", fontweight="bold")
    ax2.text(x[i] + w / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color="#0F766E", fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(["Short\n(8)", "Med\n(64)", "Long\n(512)", "VLong\n(2048)", "Skewed\n(Hubs)"], fontsize=7.8)
ax2.set_ylabel("Throughput (GFLOP/s)", fontsize=8.2, fontweight="bold", color="#334155")
ax2.set_ylim(0, max(vector_gf) * 1.18)
ax2.set_title("Compute Throughput (2 × NNZ / time)", fontsize=9, fontweight="bold", color=NAVY)
ax2.legend(frameon=False, fontsize=7.8, loc="upper left")

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "chart_cp4_perf.png"), dpi=300)
plt.close()


# ---------------------------------------------------------------------------
# Chart 4 (CP 5): Speedup Crossover & Load Imbalance Effect
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.8, 3.25), dpi=300)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

bar_colors = [CORAL if sp < 1.0 else TEAL for sp in speedups]
bars = ax.bar(x, speedups, width=0.52, color=bar_colors, edgecolor="#1E293B", linewidth=0.6, zorder=3)
ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.3, zorder=4, label="Parity (1.0x)")
ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for b, sp in zip(bars, speedups):
    ax.text(
        b.get_x() + b.get_width() / 2,
        b.get_height() + 0.12,
        f"{sp:.2f}x",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#1E293B",
    )

ax.set_xticks(x)
ax.set_xticklabels(["Short\n(8)", "Medium\n(64)", "Long\n(512)", "VLong\n(2048)", "Skewed\n(Hubs)"], fontsize=8)
ax.set_ylabel("Vector CSR Speedup over Scalar CSR", fontsize=8.5, fontweight="bold", color="#334155")
ax.set_ylim(0, max(speedups) * 1.18)
ax.set_title("Effect of Row Length & Skew on Kernel Speedup", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
ax.legend(frameon=True, facecolor="#FEF2F2", edgecolor="#FECACA", fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "chart_cp5_speedup.png"), dpi=300)
plt.close()

print("Charts generated successfully.")
