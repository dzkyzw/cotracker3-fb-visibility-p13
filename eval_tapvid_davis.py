"""
Skrip Evaluasi CoTracker3 + Uji Balik pada TAP-Vid DAVIS (Paket P13).

Menjalankan:
1. Baseline asli (`cotracker3_offline`)
2. Pembanding aturan 1 bingkai (`one_frame`)
3. Metode usulan aturan 2 bingkai berturut-turut (`two_consecutive`)
menggunakan titik awal (first query) dan lintasan balik yang IDENTIK.

Pembagian data (30 video TAP-Vid DAVIS, deterministik seed=42):
- Subset validasi (`--split val`, 10 video): dipakai pada Tahap 2 untuk
  menetapkan ambang jarak piksel (threshold).
- Subset uji (`--split test`, 20 video): disimpan terpisah untuk perbandingan
  akhir pada Tahap 3.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import platform
import random
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from fb_visibility import (
    apply_fb_visibility_rule,
    run_cotracker3_forward_backward,
    summarize_fb_flip_stats,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_env_info(cotracker_repo_dir: str | None = None) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cotracker_commit": "unknown",
    }
    if cotracker_repo_dir and os.path.isdir(cotracker_repo_dir):
        try:
            commit = subprocess.check_output(
                ["git", "-C", cotracker_repo_dir, "rev-parse", "HEAD"],
                text=True,
            ).strip()
            info["cotracker_commit"] = commit
        except Exception:
            pass
    return info


def decode_davis_video(video_raw: Any, target_hw: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """Mengubah entri video TAP-Vid DAVIS (JPEG bytes atau ndarray) ke (T, H, W, 3) uint8."""
    H_t, W_t = target_hw
    frames: List[np.ndarray] = []
    if isinstance(video_raw, np.ndarray) and video_raw.ndim == 4:
        for f in video_raw:
            img = Image.fromarray(f).convert("RGB").resize((W_t, H_t), Image.BILINEAR)
            frames.append(np.asarray(img, dtype=np.uint8))
    else:
        for item in video_raw:
            if isinstance(item, (bytes, bytearray)):
                img = Image.open(io.BytesIO(item)).convert("RGB")
            elif isinstance(item, np.ndarray):
                img = Image.fromarray(item).convert("RGB")
            else:
                raise TypeError(f"Tipe frame tidak didukung: {type(item)}")
            img = img.resize((W_t, H_t), Image.BILINEAR)
            frames.append(np.asarray(img, dtype=np.uint8))
    return np.stack(frames, axis=0)  # (T, H, W, 3)


def sample_first_queries(
    points_norm: np.ndarray,
    occluded: np.ndarray,
    target_hw: Tuple[int, int] = (256, 256),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Menyiapkan protokol evaluasi standar TAP-Vid 'first query'.

    Args:
        points_norm: (N, T, 2) koordinat (x, y) ternormalisasi dalam [0, 1].
        occluded: (N, T) bool (True = tertutup, False = terlihat).
        target_hw: (H, W) resolusi evaluasi (default 256x256).

    Returns:
        queries: (N_valid, 3) float32 berisi (t_q, x_px, y_px)
        gt_tracks: (N_valid, T, 2) float32 dalam piksel (256x256)
        gt_occluded: (N_valid, T) bool
        query_frames: (N_valid,) int64
    """
    H, W = target_hw
    N, T, _ = points_norm.shape
    queries_list = []
    valid_point_indices = []
    q_frames = []

    for i in range(N):
        vis_idx = np.where(~occluded[i])[0]
        if len(vis_idx) == 0:
            continue
        t_q = int(vis_idx[0])
        if t_q >= T - 1:
            continue
        x_px = float(points_norm[i, t_q, 0] * W)
        y_px = float(points_norm[i, t_q, 1] * H)
        queries_list.append([float(t_q), x_px, y_px])
        valid_point_indices.append(i)
        q_frames.append(t_q)

    idx = np.array(valid_point_indices, dtype=np.int64)
    gt_tracks = np.empty((len(idx), T, 2), dtype=np.float32)
    gt_tracks[..., 0] = points_norm[idx, :, 0] * W
    gt_tracks[..., 1] = points_norm[idx, :, 1] * H
    gt_occluded = occluded[idx].astype(bool)
    queries = np.array(queries_list, dtype=np.float32)
    return queries, gt_tracks, gt_occluded, np.array(q_frames, dtype=np.int64)


def compute_tapvid_metrics(
    query_frames: np.ndarray,
    gt_occluded: np.ndarray,
    gt_tracks: np.ndarray,
    pred_occluded: np.ndarray,
    pred_tracks: np.ndarray,
) -> Dict[str, float]:
    """
    Implementasi standar metrik TAP-Vid (Doersch et al., NeurIPS 2022)
    pada skala evaluasi 256x256 dalam mode 'first query'.

    Semua input berbentuk:
        query_frames  : (N,) int
        gt_occluded   : (N, T) bool (True = tertutup)
        gt_tracks     : (N, T, 2) float dalam piksel 256x256
        pred_occluded : (N, T) bool (True = tertutup)
        pred_tracks   : (N, T, 2) float dalam piksel 256x256
    """
    N, T = gt_occluded.shape
    time_grid = np.arange(T)[None, :]  # (1, T)
    # Pada mode 'first', evaluasi dilakukan pada semua frame SETELAH query frame
    eval_points = time_grid > query_frames[:, None]  # (N, T)

    # 1. Occlusion Accuracy (OA)
    occ_acc = float(np.mean(pred_occluded[eval_points] == gt_occluded[eval_points]) * 100.0)

    # 2. delta_vis_avg & Average Jaccard (AJ) pada ambang {1, 2, 4, 8, 16} px
    gt_visible = (~gt_occluded) & eval_points
    pred_visible = (~pred_occluded) & eval_points
    dist = np.linalg.norm(pred_tracks - gt_tracks, axis=-1)  # (N, T)

    pts_within_list = []
    jaccard_list = []
    for thresh in (1.0, 2.0, 4.0, 8.0, 16.0):
        within = dist < thresh
        # Proporsi titik GT visible yang berada di dalam ambang
        if gt_visible.sum() > 0:
            pts_within = float(np.sum(within & gt_visible) / np.sum(gt_visible))
        else:
            pts_within = 0.0
        pts_within_list.append(pts_within)

        # Jaccard: TP / (TP + FP + FN)
        tp = float(np.sum(within & gt_visible & pred_visible))
        fp = float(np.sum(pred_visible & ((~gt_visible) | (~within))))
        fn = float(np.sum(gt_visible & (~pred_visible)))
        denom = tp + fp + fn
        jaccard = (tp / denom) if denom > 0 else 0.0
        jaccard_list.append(jaccard)

    return {
        "AJ": float(np.mean(jaccard_list) * 100.0),
        "delta_vis_avg": float(np.mean(pts_within_list) * 100.0),
        "OA": occ_acc,
    }


def split_davis_videos(
    video_names: List[str],
    val_count: int = 10,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Membagi daftar video TAP-Vid DAVIS secara deterministik menjadi val dan test."""
    names = sorted(video_names)
    rng = random.Random(seed)
    rng.shuffle(names)
    val_names = sorted(names[:val_count])
    test_names = sorted(names[val_count:])
    return val_names, test_names


def save_prototype_plot(
    video_name: str,
    fb_dist: np.ndarray,      # (T, N)
    gt_occ: np.ndarray,       # (N, T)
    vis_base: np.ndarray,     # (T, N)
    vis_1f: np.ndarray,       # (T, N)
    vis_2c: np.ndarray,       # (T, N)
    threshold_px: float,
    out_path: Path,
) -> None:
    """Menyimpan grafik diagnostik jarak uji balik untuk 1 titik yang mengalami oklusi."""
    T, N = fb_dist.shape
    # Pilih titik yang memiliki perubahan visibilitas paling informatif oleh aturan 2 bingkai
    flips_2c = (vis_base & (~vis_2c)).sum(axis=0)
    flips_1f = (vis_base & (~vis_1f)).sum(axis=0)
    occ_counts = gt_occ.sum(axis=1)
    scores = flips_2c * 3 + flips_1f + (occ_counts > 0).astype(int)
    p_idx = int(np.argmax(scores))

    t = np.arange(T)
    d = fb_dist[:, p_idx]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.3]}
    )

    # Panel atas: Jarak Euclidean Maju-Mundur (piksel) + arsir area GT occluded
    ax1.plot(t, d, color="#1f77b4", linewidth=1.6, label="Jarak Maju–Mundur (piksel)")
    ax1.axhline(
        threshold_px, color="#d62728", linestyle="--", linewidth=1.2,
        label=f"Ambang validasi τ = {threshold_px:.1f} px",
    )
    occ_gt_p = gt_occ[p_idx]
    ax1.fill_between(
        t, 0, max(float(np.max(d)) * 1.1, threshold_px * 1.5),
        where=occ_gt_p, color="#ff9896", alpha=0.35, label="Ground Truth: Tertutup (Occluded)",
    )
    ax1.set_ylabel("Jarak FB (piksel)")
    ax1.set_title(f"Bukti Prototipe Uji Balik — Video '{video_name}' (Titik #{p_idx})")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel bawah: Perbandingan status terlihat (1=terlihat, 0=tertutup)
    ax2.step(t, (~occ_gt_p).astype(int) + 0.06, where="mid", color="#2ca02c", lw=1.6, label="Ground Truth")
    ax2.step(t, vis_base[:, p_idx].astype(int) + 0.02, where="mid", color="#7f7f7f", lw=1.3, ls=":", label="Baseline CoTracker3")
    ax2.step(t, vis_1f[:, p_idx].astype(int) - 0.02, where="mid", color="#ff7f0e", lw=1.2, ls="--", label="Aturan 1 Bingkai")
    ax2.step(t, vis_2c[:, p_idx].astype(int) - 0.06, where="mid", color="#1f77b4", lw=1.6, label="Usulan 2 Bingkai")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["Tertutup", "Terlihat"])
    ax2.set_xlabel("Indeks Bingkai (Frame)")
    ax2.legend(loc="lower left", ncol=2, fontsize=8)
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi CoTracker3 + Uji Balik (Paket P13)")
    parser.add_argument("--davis_pkl", type=str, required=True, help="Path ke tapvid_davis.pkl")
    parser.add_argument("--split", type=str, choices=["val", "test"], default="val")
    parser.add_argument("--val_count", type=int, default=10, help="Jumlah video validasi dari 30 video DAVIS")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thresholds", type=str, default="3,5,8,10,12,16", help="Daftar ambang piksel dipisah koma")
    parser.add_argument("--max_frames", type=int, default=0, help="0 = semua bingkai, >0 = pangkas panjang klip")
    parser.add_argument("--grid_size_support", type=int, default=0, help="Grid titik support tambahan (default 0)")
    parser.add_argument("--cotracker_repo", type=str, default="co-tracker", help="Path repo co-tracker untuk catat commit")
    parser.add_argument("--output_dir", type=str, default="outputs_tahap2")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_info = get_env_info(args.cotracker_repo)
    print("=== Lingkungan Eksperimen ===")
    print(json.dumps(env_info, indent=2))

    # Muat dataset TAP-Vid DAVIS
    with open(args.davis_pkl, "rb") as f:
        davis_data = pickle.load(f)

    if isinstance(davis_data, list):
        davis_dict = {f"video_{i:02d}": item for i, item in enumerate(davis_data)}
    else:
        davis_dict = davis_data

    val_names, test_names = split_davis_videos(list(davis_dict.keys()), val_count=args.val_count, seed=args.seed)
    selected_names = val_names if args.split == "val" else test_names
    print(f"\nSplit aktif: '{args.split}' ({len(selected_names)} video): {selected_names}")

    # Muat model cotracker3_offline resmi
    print("\nMemuat model cotracker3_offline...")
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device)
    model.eval()

    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]

    # Struktur penampung hasil
    agg_baseline = []
    agg_one_frame: Dict[float, List[Dict[str, float]]] = {th: [] for th in thresholds}
    agg_two_cons: Dict[float, List[Dict[str, float]]] = {th: [] for th in thresholds}
    per_video_records = []
    fwd_times, bwd_times, frame_counts = [], [], []
    plot_saved = False

    for idx_v, vname in enumerate(selected_names, start=1):
        sample = davis_dict[vname]
        video_np = decode_davis_video(sample["video"], target_hw=(256, 256))
        points_norm = np.asarray(sample["points"], dtype=np.float32)
        occluded = np.asarray(sample["occluded"], dtype=bool)

        if args.max_frames > 0 and video_np.shape[0] > args.max_frames:
            video_np = video_np[: args.max_frames]
            points_norm = points_norm[:, : args.max_frames, :]
            occluded = occluded[:, : args.max_frames]

        queries_np, gt_tracks, gt_occ, q_frames = sample_first_queries(points_norm, occluded, target_hw=(256, 256))
        if len(queries_np) == 0:
            continue

        video_t = torch.from_numpy(video_np).permute(0, 3, 1, 2).float().unsqueeze(0).to(device)  # (1,T,3,H,W)
        queries_t = torch.from_numpy(queries_np).float().unsqueeze(0).to(device)  # (1,N,3)

        # Jalankan maju + balik SEKALI per video (lintasan balik identik untuk semua ambang & aturan!)
        fb_out = run_cotracker3_forward_backward(
            model=model,
            video=video_t,
            queries=queries_t,
            enable_fb_check=True,
            grid_size_support=args.grid_size_support,
        )

        fwd_times.append(fb_out.forward_time_sec)
        bwd_times.append(fb_out.backward_time_sec)
        frame_counts.append(video_np.shape[0])

        # Evaluasi Baseline
        tracks_base_t, vis_base_t = apply_fb_visibility_rule(fb_out, threshold_px=0.0, mode="baseline")
        pred_tracks_np = tracks_base_t[0].permute(1, 0, 2).cpu().numpy()       # (N, T, 2)
        pred_occ_base = (~vis_base_t[0]).permute(1, 0).cpu().numpy()           # (N, T)
        m_base = compute_tapvid_metrics(q_frames, gt_occ, gt_tracks, pred_occ_base, pred_tracks_np)
        agg_baseline.append(m_base)

        vid_rec: Dict[str, Any] = {
            "video": vname,
            "num_frames": int(video_np.shape[0]),
            "num_points": int(len(queries_np)),
            "forward_time_sec": round(fb_out.forward_time_sec, 4),
            "backward_time_sec": round(fb_out.backward_time_sec, 4),
            "baseline": m_base,
            "thresholds": {},
        }

        for th in thresholds:
            _, vis_1f_t = apply_fb_visibility_rule(fb_out, threshold_px=th, mode="one_frame")
            _, vis_2c_t = apply_fb_visibility_rule(fb_out, threshold_px=th, mode="two_consecutive")

            pred_occ_1f = (~vis_1f_t[0]).permute(1, 0).cpu().numpy()
            pred_occ_2c = (~vis_2c_t[0]).permute(1, 0).cpu().numpy()

            m_1f = compute_tapvid_metrics(q_frames, gt_occ, gt_tracks, pred_occ_1f, pred_tracks_np)
            m_2c = compute_tapvid_metrics(q_frames, gt_occ, gt_tracks, pred_occ_2c, pred_tracks_np)

            agg_one_frame[th].append(m_1f)
            agg_two_cons[th].append(m_2c)

            vid_rec["thresholds"][str(th)] = {
                "one_frame": m_1f,
                "two_consecutive": m_2c,
                "flips_one_frame": summarize_fb_flip_stats(vis_base_t, vis_1f_t)["flipped_vis_to_occ"],
                "flips_two_consecutive": summarize_fb_flip_stats(vis_base_t, vis_2c_t)["flipped_vis_to_occ"],
            }

            # Simpan 1 grafik bukti prototipe berjalan pada video pertama dengan ambang 5.0 (atau ambang ke-2)
            ref_th = 5.0 if 5.0 in thresholds else thresholds[0]
            if (not plot_saved) and th == ref_th:
                save_prototype_plot(
                    video_name=vname,
                    fb_dist=fb_out.fb_distance_px[0].cpu().numpy(),
                    gt_occ=gt_occ,
                    vis_base=vis_base_t[0].cpu().numpy(),
                    vis_1f=vis_1f_t[0].cpu().numpy(),
                    vis_2c=vis_2c_t[0].cpu().numpy(),
                    threshold_px=th,
                    out_path=out_dir / f"prototype_proof_{vname}.png",
                )
                plot_saved = True

        per_video_records.append(vid_rec)
        print(
            f"[{idx_v:02d}/{len(selected_names)}] {vname:<20} | T={video_np.shape[0]:3d} N={len(queries_np):2d} "
            f"| Base AJ={m_base['AJ']:.2f} OA={m_base['OA']:.2f} "
            f"| Fwd={fb_out.forward_time_sec:.2f}s Bwd={fb_out.backward_time_sec:.2f}s"
        )

    def _mean_metrics(items: List[Dict[str, float]]) -> Dict[str, float]:
        return {
            "AJ": round(float(np.mean([x["AJ"] for x in items])), 2),
            "delta_vis_avg": round(float(np.mean([x["delta_vis_avg"] for x in items])), 2),
            "OA": round(float(np.mean([x["OA"] for x in items])), 2),
        }

    base_summary = _mean_metrics(agg_baseline)
    total_fwd = float(np.sum(fwd_times))
    total_bwd = float(np.sum(bwd_times))
    total_frames = int(np.sum(frame_counts))

    summary_rows = []
    for th in thresholds:
        m1 = _mean_metrics(agg_one_frame[th])
        m2 = _mean_metrics(agg_two_cons[th])
        summary_rows.append(
            {
                "threshold_px": th,
                "one_frame": m1,
                "two_consecutive": m2,
                "delta_two_vs_base": {
                    "AJ": round(m2["AJ"] - base_summary["AJ"], 2),
                    "OA": round(m2["OA"] - base_summary["OA"], 2),
                },
            }
        )

    # Pilih ambang terbaik pada split validasi berdasarkan AJ (tie-breaker OA)
    best_row = max(
        summary_rows,
        key=lambda r: (r["two_consecutive"]["AJ"], r["two_consecutive"]["OA"]),
    )

    output_payload = {
        "env": env_info,
        "config": {
            "split": args.split,
            "seed": args.seed,
            "val_count": args.val_count,
            "max_frames": args.max_frames,
            "grid_size_support": args.grid_size_support,
            "eval_resolution": "256x256",
            "query_mode": "first",
            "val_videos": val_names,
            "test_videos": test_names,
        },
        "inference_cost": {
            "num_videos": len(per_video_records),
            "total_frames": total_frames,
            "mean_forward_sec_per_video": round(float(np.mean(fwd_times)), 3),
            "mean_backward_sec_per_video": round(float(np.mean(bwd_times)), 3),
            "mean_total_fb_sec_per_video": round(float(np.mean(fwd_times) + np.mean(bwd_times)), 3),
            "overhead_ratio": round((total_fwd + total_bwd) / max(total_fwd, 1e-9), 2),
            "ms_per_frame_baseline": round((total_fwd / max(total_frames, 1)) * 1000.0, 2),
            "ms_per_frame_fb": round(((total_fwd + total_bwd) / max(total_frames, 1)) * 1000.0, 2),
        },
        "baseline_summary": base_summary,
        "threshold_sweep": summary_rows,
        "best_threshold_two_consecutive": best_row,
        "per_video": per_video_records,
    }

    out_json = out_dir / f"results_{args.split}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print("\n================ RINGKASAN HASIL ================")
    print(f"Baseline CoTracker3 ({args.split}): AJ={base_summary['AJ']:.2f} | OA={base_summary['OA']:.2f} | d_vis={base_summary['delta_vis_avg']:.2f}")
    print(f"{'Ambang (px)':<12} | {'1-Bingkai AJ':<12} {'1-Bingkai OA':<12} | {'2-Bingkai AJ':<12} {'2-Bingkai OA':<12}")
    print("-" * 72)
    for row in summary_rows:
        print(
            f"{row['threshold_px']:<12.1f} | "
            f"{row['one_frame']['AJ']:<12.2f} {row['one_frame']['OA']:<12.2f} | "
            f"{row['two_consecutive']['AJ']:<12.2f} {row['two_consecutive']['OA']:<12.2f}"
        )
    print("-" * 72)
    print(
        f"Ambang terbaik (2-bingkai): tau = {best_row['threshold_px']} px "
        f"(AJ={best_row['two_consecutive']['AJ']:.2f}, OA={best_row['two_consecutive']['OA']:.2f})"
    )
    print(f"Biaya inferensi: Baseline {output_payload['inference_cost']['mean_forward_sec_per_video']:.3f}s/video "
          f"vs Uji Balik {output_payload['inference_cost']['mean_total_fb_sec_per_video']:.3f}s/video "
          f"(rasio {output_payload['inference_cost']['overhead_ratio']:.2f}x)")
    print(f"Hasil lengkap tersimpan di: {out_json}")


if __name__ == "__main__":
    main()
