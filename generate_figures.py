"""
Skrip pembuatan grafik berkualitas publikasi (300 DPI) untuk Paper Akhir Tahap 3 (Paket P13).

Menghasilkan 4 gambar utama dari keluaran eksperimen nyata di `outputs_tahap3/`:
1. fig1_anchor_audit_val.png       : Audit reliabilitas jangkar pada 10 video validasi (235 track).
2. fig2_test_comparison_cost.png   : Perbandingan delta AJ/OA (95% Bootstrap CI) & trade-off biaya pada 20 video uji.
3. fig3_occlusion_regimes.png      : Pemecahan kinerja pada oklusi singkat, panjang, reappearance, & pasca-muncul-kembali.
4. fig4_qualitative_cases.png      : Contoh kasus berhasil, penyelamatan anchor drift, dan kasus gagal cycle drift.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def load_csv(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_fig1_anchor_audit(out_dir: Path, full_data: dict) -> None:
    rows5 = load_csv(out_dir / "val_anchor_audit_tau5.csv")
    audit5 = full_data["validation"]["anchor_audit_summary_tau5"]
    audit16 = full_data["validation"]["anchor_audit_summary_tau16"]

    # Kumpulkan return error & seg_len pada jangkar lama untuk GT-visible vs GT-occluded
    ret_vis, ret_occ = [], []
    seg_vis, seg_occ = [], []
    for r in rows5:
        if r["last_has_valid_anchor"] != "True":
            continue
        re_s = r["last_return_err_px"]
        if re_s in ("", "None"):
            continue
        re_v = float(re_s)
        sl_v = float(r["last_stable_seg_len"])
        if r["last_anchor_gt_visible"] == "True":
            ret_vis.append(re_v)
            seg_vis.append(sl_v)
        else:
            ret_occ.append(re_v)
            seg_occ.append(sl_v)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))

    # Panel (a): Perbandingan fitur reliabilitas jangkar GT-Terlihat vs GT-Tertutup
    cats = ["Galat Pulang\n$d_{t_q}$ (px)", "Panjang Segmen\nStabil (bingkai)"]
    vis_means = [float(np.mean(ret_vis)), float(np.mean(seg_vis))]
    occ_means = [float(np.mean(ret_occ)), float(np.mean(seg_occ))]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, vis_means, width=w, color="#1f77b4", label=f"Jangkar GT-Terlihat (n={len(ret_vis)})")
    b2 = ax1.bar(x + w / 2, occ_means, width=w, color="#d62728", label=f"Jangkar GT-Tertutup (n={len(ret_occ)})")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.45, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, max(vis_means + occ_means) * 1.24)
    ax1.set_ylabel("Nilai Rata-rata pada Validasi")
    ax1.set_title("(a) Ciri Jangkar Lama: Terlihat vs Tertutup")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (b): False occlusion flips & kemurnian jangkar lintas strategi
    strats = ["Jangkar\nLama", "Jangkar\nStabil", "Stabil +\nGating", "Oracle\n(GT)"]
    fo5 = [
        audit5["last"]["total_false_occ_flips"],
        audit5["stable"]["total_false_occ_flips"],
        full_data["validation"]["best_gated_selective"]["summary"]["flip_false"],
        audit5["oracle"]["total_false_occ_flips"],
    ]
    fo16 = [
        audit16["last"]["total_false_occ_flips"],
        audit16["stable"]["total_false_occ_flips"],
        full_data["validation"]["best_gated_selective"]["summary"]["flip_false"],
        audit16["oracle"]["total_false_occ_flips"],
    ]
    x2 = np.arange(len(strats))
    b3 = ax2.bar(x2 - w / 2, fo5, width=w, color="#ff7f0e", label="False Occlusion ($\\tau=5$ px)")
    b4 = ax2.bar(x2 + w / 2, fo16, width=w, color="#2ca02c", label="False Occlusion ($\\tau=16$ px / Gated)")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 18, f"{int(h)}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(strats)
    ax2.set_ylim(0, max(fo5) * 1.18)
    ax2.set_ylabel("Jumlah Flip Salah (Bingkai)")
    ax2.set_title("(b) False Occlusion pada 10 Video Validasi")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(out_dir / "fig1_anchor_audit_val.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_test_comparison(out_dir: Path, full_data: dict) -> None:
    methods = full_data["test"]["methods"]

    plot_items = [
        ("cheap_vc_thr", "Kalibrasi vis*conf > 0,70", "#2ca02c"),
        ("cheap_vis_thr", "Kalibrasi vis > 0,70", "#1b9e77"),
        ("stable_gated_selective", "Stabil + Gating (Selektif)", "#1f77b4"),
        ("stable_2c_val", "Jangkar Stabil 2-Bingkai (16 px)", "#386cb0"),
        ("last_2c_val", "Jangkar Lama 2-Bingkai (16 px)", "#ff7f0e"),
        ("last_1f_val", "Jangkar Lama 1-Bingkai (16 px)", "#fdae6b"),
        ("oracle_gt_2c", "[Diag.] Oracle Koord. GT (16 px)", "#9467bd"),
        ("oracle_fwd_2c", "[Diag.] Oracle Koord. Maju (16 px)", "#8c564b"),
        ("last_2c_t5", "Jangkar Lama 2-Bingkai (5 px)", "#d62728"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Forest plot delta AJ (95% Bootstrap CI)
    y_pos = np.arange(len(plot_items))
    for idx, (k, label, col) in enumerate(plot_items):
        b = methods[k]["bootstrap_vs_baseline"]["delta_AJ"]
        mean_d = b["mean_diff"]
        lo = mean_d - b["ci95_low"]
        hi = b["ci95_high"] - mean_d
        ax1.errorbar(
            mean_d, idx, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col,
            elinewidth=1.8, capsize=3.5, markersize=5.5
        )
        offset = 0.22 if mean_d >= 0 else -0.22
        ha = "left" if mean_d >= 0 else "right"
        x_txt = b["ci95_high"] + 0.15 if mean_d >= 0 else b["ci95_low"] - 0.15
        ax1.text(x_txt, idx, f"{mean_d:+.2f}", va="center", ha=ha, fontsize=7.5, color=col, fontweight="bold")

    ax1.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([p[1] for p in plot_items])
    ax1.invert_yaxis()
    ax1.set_xlim(-7.2, 6.8)
    ax1.set_xlabel("$\\Delta$AJ terhadap Baseline (%) dengan 95% Bootstrap CI")
    ax1.set_title("(a) Selisih Kinerja pada 20 Video Uji")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel (b): Trade-off AJ vs Waktu Inferensi per Video
    scatter_items = [
        ("baseline", "Baseline (1,00x)", "#555555", "s", (0.7, -0.75)),
        ("cheap_vc_thr", "Kalibrasi vis*conf (1,00x)", "#2ca02c", "*", (0.9, 0.45)),
        ("cheap_vis_thr", "Kalibrasi vis (1,00x)", "#1b9e77", "D", (0.9, -0.65)),
        ("stable_gated_selective", "Stabil+Gating\nSelektif (1,47x)", "#1f77b4", "^", (-2.6, 1.05)),
        ("stable_2c_val", "Jangkar Stabil (2,04x)", "#386cb0", "o", (-6.4, 0.55)),
        ("last_2c_val", "Jangkar Lama 16 px (2,04x)", "#ff7f0e", "o", (-7.3, -0.45)),
        ("oracle_fwd_2c", "Oracle Maju (2,02x)", "#8c564b", "X", (-6.2, -0.25)),
        ("last_2c_t5", "Jangkar Lama 5 px (2,04x)", "#d62728", "v", (-7.0, -0.55)),
    ]
    for k, lbl, col, mk, (dx, dy) in scatter_items:
        t_sec = methods[k]["cost"]["mean_total_sec_per_video"]
        aj = methods[k]["summary"]["AJ"]
        sz = 110 if mk == "*" else 55
        ax2.scatter([t_sec], [aj], c=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidths=0.6)
        ax2.annotate(
            lbl, (t_sec, aj), xytext=(t_sec + dx, aj + dy),
            fontsize=7.2, color=col, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.6),
        )

    ax2.axhline(methods["baseline"]["summary"]["AJ"], color="#777777", linestyle=":", linewidth=1.0)
    ax2.set_xlim(9.5, 22.8)
    ax2.set_ylim(60.6, 71.2)
    ax2.set_xlabel("Rata-rata Waktu Inferensi per Video (detik)")
    ax2.set_ylabel("Average Jaccard — AJ (%)")
    ax2.set_title("(b) Trade-off Akurasi vs Biaya Komputasi")
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(out_dir / "fig2_test_comparison_cost.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_occlusion_regimes(out_dir: Path, full_data: dict) -> None:
    methods = full_data["test"]["methods"]
    sel = [
        ("baseline", "Baseline\n(vis > 0,90)", "#666666"),
        ("cheap_vis_thr", "Kalibrasi\n(vis > 0,70)", "#2ca02c"),
        ("last_2c_t5", "Lama 2-B\n(5 px)", "#d62728"),
        ("last_2c_val", "Lama 2-B\n(16 px)", "#ff7f0e"),
        ("stable_2c_val", "Stabil 2-B\n(16 px)", "#386cb0"),
        ("stable_gated_selective", "Stabil+Gating\nSelektif", "#1f77b4"),
        ("oracle_fwd_2c", "Oracle Maju\n(16 px)", "#8c564b"),
    ]

    regimes = [
        ("short_occ", "occ_recall_pct", "Recall Oklusi\nSingkat (1–5 f)"),
        ("long_occ", "occ_recall_pct", "Recall Oklusi\nPanjang (>=6 f)"),
        ("reappear_occ", "occ_recall_pct", "Recall Oklusi\nMuncul Kembali"),
        ("post_reappear_vis", "vis_accuracy_pct", "Akurasi Terlihat\nPasca-Muncul"),
    ]

    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    x = np.arange(len(regimes))
    n_m = len(sel)
    w = 0.80 / n_m

    for i, (mkey, mlbl, col) in enumerate(sel):
        vals = [methods[mkey]["regimes"][rk][mk] for rk, mk, _ in regimes]
        pos = x - 0.40 + w * (i + 0.5)
        bars = ax.bar(pos, vals, width=w * 0.92, color=col, label=mlbl.replace("\n", " "))
        if mkey in ("baseline", "cheap_vis_thr", "last_2c_t5"):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([r[2] for r in regimes])
    ax.set_ylim(55, 106)
    ax.set_ylabel("Persentase (%)")
    ax.set_title("Perbandingan Kinerja pada Kondisi Oklusi Singkat, Panjang, dan Kemunculan Kembali (20 Video Uji)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(out_dir / "fig3_occlusion_regimes.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_qualitative_cases(out_dir: Path) -> None:
    traces = json.load(open(out_dir / "test_case_traces.json", encoding="utf-8"))

    # Panel 1: Berhasil (parkour) — uji balik menangkap oklusi yang terlewat baseline
    # Panel 2: Penyelamatan anchor drift (scooter-black track #22)
    # Panel 3: Gagal cycle drift meski jangkar GT-visible (kite-surf track #13)
    cases = [
        ("success_fb_parkour", "Kasus A (Berhasil Deteksi Oklusi): Video 'parkour'", 16.0, "last"),
        ("saved_drift_1", "Kasus B (Penyelamatan Anchor Drift oleh Stabil+Gating): Video 'scooter-black'", 16.0, "compare"),
        ("failure_l2_0", "Kasus C (Gagal Cycle Drift meski Jangkar GT-Terlihat): Video 'kite-surf'", 16.0, "compare"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(8.8, 8.6))

    for ax, (key, title_prefix, tau, mode) in zip(axes, cases):
        tr = traces[key]
        meta = tr["meta"]
        T = meta["num_frames"]
        t = np.arange(T)
        gt_occ = np.array(tr["gt_occ"], dtype=bool)
        d_last = np.array([np.nan if v is None else float(v) for v in tr["fb_dist_last"]])
        d_stab = np.array([np.nan if v is None else float(v) for v in tr["fb_dist_stable"]])

        ax.plot(t, d_last, color="#d62728", lw=1.6, label=f"Jarak FB Jangkar Lama (t={meta['anchor_last']}, $d_{{t_q}}$={meta['ret_err_last']:.1f} px)")
        if mode == "compare":
            ax.plot(t, d_stab, color="#1f77b4", lw=1.5, ls="--", label=f"Jarak FB Jangkar Stabil (t={meta['anchor_stable']}, $d_{{t_q}}$={meta['ret_err_stable']:.1f} px)")

        ax.axhline(tau, color="#333333", ls=":", lw=1.2, label=f"Ambang $\\tau$ = {tau:.0f} px")
        ymax = max(np.nanmax(d_last) if not np.all(np.isnan(d_last)) else tau * 1.5, tau * 1.3) * 1.32
        tq = meta["t_query"]
        if tq > 0:
            ax.axvspan(0, tq, color="#dddddd", alpha=0.55, label=f"Pra-kueri ($t \\leq {tq}$)")
            ax.axvline(tq, color="#555555", ls="--", lw=1.0)
        gt_occ_eval = gt_occ & (t > tq)
        if gt_occ_eval.any():
            ax.fill_between(t, 0, ymax, where=gt_occ_eval, color="#ff9896", alpha=0.38, label="GT: Tertutup (Evaluasi)")

        # Tandai frame flip
        vis_b = np.array(tr["vis_base"], dtype=bool)
        if key == "success_fb_parkour":
            vis_c = np.array(tr["vis_last_2c_16"], dtype=bool)
            fl_ok = vis_b & (~vis_c) & gt_occ_eval
            fl_er = vis_b & (~vis_c) & (~gt_occ) & (t > tq)
            if fl_ok.any():
                ax.scatter(t[fl_ok], d_last[fl_ok], color="#2ca02c", s=40, zorder=6, label=f"Flip Benar ({fl_ok.sum()} bingkai)")
            if fl_er.any():
                ax.scatter(t[fl_er], d_last[fl_er], color="#ff7f0e", marker="x", s=42, zorder=6, label=f"Flip Salah ({fl_er.sum()} bingkai)")
        else:
            vis_l2 = np.array(tr["vis_last_2c"], dtype=bool)
            fl_er = vis_b & (~vis_l2) & (~gt_occ) & (t > tq)
            if fl_er.any():
                ax.scatter(t[fl_er], d_last[fl_er], color="#d62728", marker="x", s=26, zorder=5, label=f"False Occlusion Lama ({fl_er.sum()} bingkai; Stabil+Gating: 0)")

        ax.axvline(meta["anchor_last"], color="#d62728", ls="-.", lw=1.0, alpha=0.7)
        if mode == "compare" and meta["anchor_stable"] != meta["anchor_last"]:
            ax.axvline(meta["anchor_stable"], color="#1f77b4", ls="-.", lw=1.0, alpha=0.7)

        ax.set_xlim(0, T - 1)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Jarak FB (px)")
        ax.set_title(f"{title_prefix} — Titik #{meta['track_id']} ($t_q$={tq})")
        ax.legend(loc="upper left" if key == "success_fb_parkour" else "upper right", fontsize=7.0, framealpha=0.94, ncol=2)
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[-1].set_xlabel("Indeks Bingkai (Frame)")
    plt.tight_layout()
    fig.savefig(out_dir / "fig4_qualitative_cases.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path("outputs_tahap3")
    full_data = json.load(open(out_dir / "p13_full_results.json", encoding="utf-8"))
    make_fig1_anchor_audit(out_dir, full_data)
    make_fig2_test_comparison(out_dir, full_data)
    make_fig3_occlusion_regimes(out_dir, full_data)
    make_fig4_qualitative_cases(out_dir)
    print("Berhasil membuat 4 grafik di outputs_tahap3/:")
    for p in sorted(out_dir.glob("fig*.png")):
        print(" ", p.name, f"({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
