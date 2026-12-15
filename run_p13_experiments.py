"""
Skrip Eksperimen Lengkap Paket P13 (Revisi Tahap 2 + Evaluasi Final Tahap 3).

Menjalankan secara deterministik (seed=42, split 10 val / 20 test pada TAP-Vid DAVIS):
1. Validasi (10 video):
   - Reproduksi baseline CoTracker3 (vis_prob > 0.9) dan aturan Tahap 2 (1-bingkai & 2-bingkai, jangkar terakhir).
   - Audit lokasi jangkar per track (val_anchor_audit.csv): bingkai jangkar, confidence, panjang segmen stabil,
     gerak lokal, galat pulang ke kueri (d_{t_q}), jarak FB, diagnosis GT-visible jangkar, dan false occlusion.
   - Kalibrasi pembanding murah (threshold visibility bawaan: vis_prob dan vis_prob*conf_prob, 1.00x biaya).
   - Perbandingan jangkar lama, jangkar stabil, jangkar stabil + gating/abstention, uji balik selektif hemat biaya,
     dan diagnostik batas atas Oracle Anchor (menggunakan anotasi GT).
   - Penguncian seluruh hiperparameter optimal dari validasi (tanpa kebocoran ke data uji).

2. Pengujian Final (20 video terpisah):
   - Evaluasi semua varian dengan hiperparameter terkunci dari validasi pada protokol first-query 256x256 identik.
   - Pelaporan metrik lengkap: AJ, OA, delta_vis_avg, Occlusion Precision/Recall/F1, False Occlusion Rate,
     jumlah flip benar vs salah, False-Occluded Track Rate, Bootstrap per video (10.000 resample, 95% CI),
     dan biaya inferensi nyata per video (detik/video, ms/bingkai, overhead, % track diproses).
   - Analisis pemecahan kondisi oklusi: oklusi singkat (1-5 bingkai), oklusi panjang (>=6 bingkai),
     oklusi sebelum muncul kembali, dan segmen terlihat pasca-muncul-kembali (reappearance).
   - Penyimpanan data jejak lengkap untuk visualisasi kasus berhasil, kasus gagal, dan audit jangkar.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from eval_tapvid_davis import (
    compute_tapvid_metrics,
    decode_davis_video,
    sample_first_queries,
    split_davis_videos,
)
from fb_visibility import (
    ForwardBackwardOutput,
    ForwardInferenceOutput,
    apply_fb_visibility_rule,
    run_backward_from_anchors,
    run_cotracker3_forward_only,
    select_anchors,
    select_uncertain_tracks,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_env_info(cotracker_repo_dir: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cotracker_commit": "unknown",
        "model_name": "cotracker3_offline",
    }
    if os.path.isdir(cotracker_repo_dir):
        try:
            info["cotracker_commit"] = subprocess.check_output(
                ["git", "-C", cotracker_repo_dir, "rev-parse", "--short", "HEAD"],
                text=True,
            ).strip()
        except Exception:
            pass
    return info


def compute_detailed_metrics(
    query_frames: np.ndarray,
    gt_occluded: np.ndarray,
    gt_tracks: np.ndarray,
    pred_occluded: np.ndarray,
    pred_tracks: np.ndarray,
    base_occluded: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Menghitung metrik TAP-Vid (AJ, OA, delta_vis_avg) plus metrik oklusi terperinci:
    - Occlusion Precision, Recall, F1 (kelas positif = occluded)
    - False Occlusion Rate (% bingkai GT-visible yang salah diprediksi occluded)
    - Jumlah flip vis->occ dibanding baseline (total, benar/TP-flip, salah/FP-flip)
    - Track-level false occlusion rate (% track yang memiliki >= 1 false occlusion / false flip)
    """
    base = compute_tapvid_metrics(query_frames, gt_occluded, gt_tracks, pred_occluded, pred_tracks)

    N, T = gt_occluded.shape
    eval_mask = np.arange(T)[None, :] > query_frames[:, None]  # (N, T)

    gt_occ = gt_occluded & eval_mask
    gt_vis = (~gt_occluded) & eval_mask
    pr_occ = pred_occluded & eval_mask
    pr_vis = (~pred_occluded) & eval_mask

    tp_occ = int(np.sum(pr_occ & gt_occ))
    fp_occ = int(np.sum(pr_occ & gt_vis))
    fn_occ = int(np.sum(pr_vis & gt_occ))
    tn_occ = int(np.sum(pr_vis & gt_vis))

    occ_prec = (tp_occ / (tp_occ + fp_occ) * 100.0) if (tp_occ + fp_occ) > 0 else 100.0
    occ_rec = (tp_occ / (tp_occ + fn_occ) * 100.0) if (tp_occ + fn_occ) > 0 else 100.0
    occ_f1 = (2 * occ_prec * occ_rec / (occ_prec + occ_rec)) if (occ_prec + occ_rec) > 0 else 0.0
    false_occ_rate = (fp_occ / max(int(gt_vis.sum()), 1)) * 100.0

    # Track-level: berapa track yang punya >= 1 bingkai false occlusion (GT visible tapi pred occluded)
    tracks_with_false_occ = int(np.sum((pr_occ & gt_vis).any(axis=1)))
    tracks_false_occ_pct = (tracks_with_false_occ / max(N, 1)) * 100.0

    flip_total = 0
    flip_correct = 0
    flip_false = 0
    tracks_with_false_flip = 0
    if base_occluded is not None:
        flipped = (~base_occluded) & pred_occluded & eval_mask
        flip_total = int(flipped.sum())
        flip_correct = int((flipped & gt_occ).sum())
        flip_false = int((flipped & gt_vis).sum())
        tracks_with_false_flip = int((flipped & gt_vis).any(axis=1).sum())

    return {
        "AJ": float(base["AJ"]),
        "delta_vis_avg": float(base["delta_vis_avg"]),
        "OA": float(base["OA"]),
        "occ_precision": float(occ_prec),
        "occ_recall": float(occ_rec),
        "occ_f1": float(occ_f1),
        "false_occ_rate": float(false_occ_rate),
        "tp_occ": tp_occ,
        "fp_occ": fp_occ,
        "fn_occ": fn_occ,
        "tn_occ": tn_occ,
        "num_eval_frames": int(eval_mask.sum()),
        "num_gt_occ_frames": int(gt_occ.sum()),
        "num_gt_vis_frames": int(gt_vis.sum()),
        "num_tracks": int(N),
        "tracks_with_false_occ": tracks_with_false_occ,
        "tracks_false_occ_pct": float(tracks_false_occ_pct),
        "flip_total": flip_total,
        "flip_correct": flip_correct,
        "flip_false": flip_false,
        "tracks_with_false_flip": tracks_with_false_flip,
    }


def aggregate_video_metrics(per_video: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mengagregasi metrik per video (rata-rata video untuk AJ/OA/d_vis seperti TAP-Vid, plus micro-counts)."""
    tp = sum(r["tp_occ"] for r in per_video)
    fp = sum(r["fp_occ"] for r in per_video)
    fn = sum(r["fn_occ"] for r in per_video)
    tn = sum(r["tn_occ"] for r in per_video)
    gt_vis_tot = sum(r["num_gt_vis_frames"] for r in per_video)
    gt_occ_tot = sum(r["num_gt_occ_frames"] for r in per_video)
    n_tracks_tot = sum(r["num_tracks"] for r in per_video)
    tracks_fo_tot = sum(r["tracks_with_false_occ"] for r in per_video)
    tracks_ff_tot = sum(r["tracks_with_false_flip"] for r in per_video)

    occ_prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 100.0
    occ_rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 100.0
    occ_f1 = (2 * occ_prec * occ_rec / (occ_prec + occ_rec)) if (occ_prec + occ_rec) > 0 else 0.0
    false_occ_rate = (fp / max(gt_vis_tot, 1)) * 100.0

    return {
        "AJ": round(float(np.mean([r["AJ"] for r in per_video])), 2),
        "delta_vis_avg": round(float(np.mean([r["delta_vis_avg"] for r in per_video])), 2),
        "OA": round(float(np.mean([r["OA"] for r in per_video])), 2),
        "occ_precision": round(float(occ_prec), 2),
        "occ_recall": round(float(occ_rec), 2),
        "occ_f1": round(float(occ_f1), 2),
        "false_occ_rate": round(float(false_occ_rate), 2),
        "tp_occ": int(tp),
        "fp_occ": int(fp),
        "fn_occ": int(fn),
        "tn_occ": int(tn),
        "num_gt_occ_frames": int(gt_occ_tot),
        "num_gt_vis_frames": int(gt_vis_tot),
        "total_tracks": int(n_tracks_tot),
        "tracks_with_false_occ": int(tracks_fo_tot),
        "tracks_false_occ_pct": round((tracks_fo_tot / max(n_tracks_tot, 1)) * 100.0, 2),
        "flip_total": int(sum(r["flip_total"] for r in per_video)),
        "flip_correct": int(sum(r["flip_correct"] for r in per_video)),
        "flip_false": int(sum(r["flip_false"] for r in per_video)),
        "tracks_with_false_flip": int(tracks_ff_tot),
        "tracks_false_flip_pct": round((tracks_ff_tot / max(n_tracks_tot, 1)) * 100.0, 2),
    }


def bootstrap_paired_diff(
    method_vals: List[float],
    base_vals: List[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Menghitung selisih rata-rata berpasangan per video dan 95% CI via bootstrap."""
    m_arr = np.asarray(method_vals, dtype=np.float64)
    b_arr = np.asarray(base_vals, dtype=np.float64)
    diffs = m_arr - b_arr
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    win_count = int(np.sum(diffs > 1e-9))
    tie_count = int(np.sum(np.abs(diffs) <= 1e-9))
    loss_count = int(np.sum(diffs < -1e-9))
    return {
        "mean_diff": round(float(diffs.mean()), 3),
        "ci95_low": round(float(ci_lo), 3),
        "ci95_high": round(float(ci_hi), 3),
        "videos_improved": win_count,
        "videos_tied": tie_count,
        "videos_worsened": loss_count,
    }


def evaluate_occlusion_regimes(
    clips_meta: List[Dict[str, Any]],
    pred_occ_per_clip: List[np.ndarray],
    short_max_len: int = 5,
) -> Dict[str, Any]:
    """
    Memecah kinerja deteksi oklusi berdasarkan 3 kondisi:
    1. Oklusi singkat (durasi 1..short_max_len bingkai)
    2. Oklusi panjang (durasi > short_max_len bingkai)
    3. Kondisi objek muncul kembali (reappearance):
       - 'reappear_occ_segment'  : bingkai oklusi yang diikuti kemunculan kembali objek
       - 'reappear_post_vis'     : bingkai terlihat setelah objek muncul kembali (cek false occlusion!)
       - 'terminal_occ_segment'  : bingkai oklusi permanen hingga akhir klip (tidak muncul kembali)
    """
    counts = {
        "short_occ": {"tp": 0, "total": 0, "segments": 0},
        "long_occ": {"tp": 0, "total": 0, "segments": 0},
        "reappear_occ": {"tp": 0, "total": 0, "segments": 0},
        "terminal_occ": {"tp": 0, "total": 0, "segments": 0},
        "post_reappear_vis": {"correct_vis": 0, "false_occ": 0, "total": 0, "tracks": 0},
    }

    for meta, pred_occ in zip(clips_meta, pred_occ_per_clip):
        gt_occ = meta["gt_occ"]          # (N, T)
        q_frames = meta["q_frames"]      # (N,)
        N, T = gt_occ.shape
        for i in range(N):
            tq = int(q_frames[i])
            t = tq + 1
            track_had_reappear = False
            while t < T:
                if gt_occ[i, t]:
                    start = t
                    while t < T and gt_occ[i, t]:
                        t += 1
                    end = t  # exclusive
                    seg_len = end - start
                    tp_seg = int(pred_occ[i, start:end].sum())

                    bucket = "short_occ" if seg_len <= short_max_len else "long_occ"
                    counts[bucket]["tp"] += tp_seg
                    counts[bucket]["total"] += seg_len
                    counts[bucket]["segments"] += 1

                    # Apakah objek muncul kembali setelah segmen oklusi ini?
                    if end < T and (~gt_occ[i, end:]).any():
                        counts["reappear_occ"]["tp"] += tp_seg
                        counts["reappear_occ"]["total"] += seg_len
                        counts["reappear_occ"]["segments"] += 1
                        track_had_reappear = True
                    else:
                        counts["terminal_occ"]["tp"] += tp_seg
                        counts["terminal_occ"]["total"] += seg_len
                        counts["terminal_occ"]["segments"] += 1
                else:
                    if track_had_reappear:
                        counts["post_reappear_vis"]["total"] += 1
                        if pred_occ[i, t]:
                            counts["post_reappear_vis"]["false_occ"] += 1
                        else:
                            counts["post_reappear_vis"]["correct_vis"] += 1
                    t += 1
            if track_had_reappear:
                counts["post_reappear_vis"]["tracks"] += 1

    out: Dict[str, Any] = {}
    for k in ("short_occ", "long_occ", "reappear_occ", "terminal_occ"):
        tot = counts[k]["total"]
        out[k] = {
            "segments": counts[k]["segments"],
            "frames": tot,
            "detected_occ_frames": counts[k]["tp"],
            "occ_recall_pct": round((counts[k]["tp"] / max(tot, 1)) * 100.0, 2),
        }
    pr = counts["post_reappear_vis"]
    out["post_reappear_vis"] = {
        "tracks_with_reappearance": pr["tracks"],
        "frames": pr["total"],
        "correct_vis_frames": pr["correct_vis"],
        "false_occ_frames": pr["false_occ"],
        "vis_accuracy_pct": round((pr["correct_vis"] / max(pr["total"], 1)) * 100.0, 2),
        "false_occ_rate_pct": round((pr["false_occ"] / max(pr["total"], 1)) * 100.0, 2),
    }
    return out


def build_anchor_audit_rows(
    clip_data: Dict[str, Any],
    tau_eval: float,
    fb_last: ForwardBackwardOutput,
    fb_stable: ForwardBackwardOutput,
    fb_oracle: ForwardBackwardOutput,
) -> List[Dict[str, Any]]:
    """Membuat baris tabel audit per track (Poin 1 Feedback Dosen)."""
    vname = clip_data["video"]
    gt_occ = clip_data["gt_occ"]         # (N, T)
    gt_tracks = clip_data["gt_tracks"]   # (N, T, 2)
    q_frames = clip_data["q_frames"]     # (N,)
    fwd_tracks = fb_last.tracks_forward[0].permute(1, 0, 2).cpu().numpy()  # (N, T, 2)
    vis_base = fb_last.visibility_forward[0].permute(1, 0).cpu().numpy()   # (N, T)

    _, vis_last_2c_t = apply_fb_visibility_rule(fb_last, threshold_px=tau_eval, mode="two_consecutive")
    _, vis_stab_2c_t = apply_fb_visibility_rule(fb_stable, threshold_px=tau_eval, mode="two_consecutive")
    _, vis_orac_2c_t = apply_fb_visibility_rule(fb_oracle, threshold_px=tau_eval, mode="two_consecutive")

    vis_last_2c = vis_last_2c_t[0].permute(1, 0).cpu().numpy()
    vis_stab_2c = vis_stab_2c_t[0].permute(1, 0).cpu().numpy()
    vis_orac_2c = vis_orac_2c_t[0].permute(1, 0).cpu().numpy()

    N, T = gt_occ.shape
    rows = []
    for i in range(N):
        tq = int(q_frames[i])
        eval_m = np.arange(T) > tq

        def _stats_for(fb_obj: ForwardBackwardOutput, vis_corr: np.ndarray) -> Dict[str, Any]:
            ta = int(fb_obj.anchor_frames[i].item())
            has_a = bool(fb_obj.has_valid_anchor[i].item())
            a_gt_vis = bool(not gt_occ[i, ta])
            a_pos_err = float(np.linalg.norm(fwd_tracks[i, ta] - gt_tracks[i, ta])) if a_gt_vis else float("nan")
            d_arr = fb_obj.fb_distance_px[0, :, i].cpu().numpy()
            vm = fb_obj.valid_mask[0, :, i].cpu().numpy() & (~np.isnan(d_arr))
            mean_d = float(np.mean(d_arr[vm])) if vm.any() else float("nan")
            max_d = float(np.max(d_arr[vm])) if vm.any() else float("nan")
            vm_vis = vm & (~gt_occ[i]) & eval_m
            mean_d_vis = float(np.mean(d_arr[vm_vis])) if vm_vis.any() else float("nan")
            ret_err = float(fb_obj.anchor_return_err_px[i].item()) if fb_obj.anchor_return_err_px is not None else float("nan")

            flipped = vis_base[i] & (~vis_corr[i]) & eval_m
            false_occ_flips = int((flipped & (~gt_occ[i])).sum())
            true_occ_flips = int((flipped & gt_occ[i]).sum())
            return {
                "anchor_frame": ta,
                "has_valid_anchor": has_a,
                "anchor_vis_prob": round(float(fb_obj.anchor_vis_prob[i].item()), 4),
                "anchor_conf_prob": round(float(fb_obj.anchor_conf_prob[i].item()), 4),
                "stable_seg_len": int(fb_obj.stable_seg_len[i].item()),
                "local_speed_px": round(float(fb_obj.anchor_local_speed[i].item()), 3),
                "mean_fb_dist": round(mean_d, 3) if not np.isnan(mean_d) else None,
                "max_fb_dist": round(max_d, 3) if not np.isnan(max_d) else None,
                "mean_fb_dist_on_gt_vis": round(mean_d_vis, 3) if not np.isnan(mean_d_vis) else None,
                "return_err_px": round(ret_err, 3) if not np.isnan(ret_err) else None,
                "anchor_gt_visible": a_gt_vis,
                "anchor_gt_pos_err_px": round(a_pos_err, 3) if not np.isnan(a_pos_err) else None,
                "false_occ_flips": false_occ_flips,
                "true_occ_flips": true_occ_flips,
            }

        sl = _stats_for(fb_last, vis_last_2c)
        ss = _stats_for(fb_stable, vis_stab_2c)
        so = _stats_for(fb_oracle, vis_orac_2c)

        row = {
            "video": vname,
            "track_id": i,
            "num_frames": T,
            "t_query": tq,
            "gt_occ_frames": int((gt_occ[i] & eval_m).sum()),
            "gt_vis_frames": int(((~gt_occ[i]) & eval_m).sum()),
        }
        for prefix, st in (("last", sl), ("stable", ss), ("oracle", so)):
            for k, v in st.items():
                row[f"{prefix}_{k}"] = v
        rows.append(row)
    return rows


def summarize_anchor_audit(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Meringkas hasil audit jangkar (jangkar terakhir vs jangkar stabil vs oracle)."""
    n_tot = len(rows)
    summary: Dict[str, Any] = {"total_tracks": n_tot}
    for prefix in ("last", "stable", "oracle"):
        valid_rows = [r for r in rows if r[f"{prefix}_has_valid_anchor"]]
        gt_vis_a = [r for r in valid_rows if r[f"{prefix}_anchor_gt_visible"]]
        gt_occ_a = [r for r in valid_rows if not r[f"{prefix}_anchor_gt_visible"]]

        ret_good = [r[f"{prefix}_return_err_px"] for r in gt_vis_a if r[f"{prefix}_return_err_px"] is not None]
        ret_bad = [r[f"{prefix}_return_err_px"] for r in gt_occ_a if r[f"{prefix}_return_err_px"] is not None]
        conf_good = [r[f"{prefix}_anchor_conf_prob"] for r in gt_vis_a]
        conf_bad = [r[f"{prefix}_anchor_conf_prob"] for r in gt_occ_a]
        seg_good = [r[f"{prefix}_stable_seg_len"] for r in gt_vis_a]
        seg_bad = [r[f"{prefix}_stable_seg_len"] for r in gt_occ_a]
        fb_vis = [r[f"{prefix}_mean_fb_dist_on_gt_vis"] for r in valid_rows if r[f"{prefix}_mean_fb_dist_on_gt_vis"] is not None]

        false_occ_total = sum(r[f"{prefix}_false_occ_flips"] for r in rows)
        false_occ_from_bad_anchor = sum(r[f"{prefix}_false_occ_flips"] for r in gt_occ_a)
        false_occ_from_good_anchor = sum(r[f"{prefix}_false_occ_flips"] for r in gt_vis_a)
        true_occ_total = sum(r[f"{prefix}_true_occ_flips"] for r in rows)

        summary[prefix] = {
            "valid_anchor_tracks": len(valid_rows),
            "valid_anchor_pct": round(len(valid_rows) / max(n_tot, 1) * 100.0, 2),
            "gt_visible_anchors": len(gt_vis_a),
            "gt_occluded_anchors": len(gt_occ_a),
            "gt_visible_anchor_pct_of_valid": round(len(gt_vis_a) / max(len(valid_rows), 1) * 100.0, 2),
            "mean_conf_gt_vis_anchor": round(float(np.mean(conf_good)), 4) if conf_good else None,
            "mean_conf_gt_occ_anchor": round(float(np.mean(conf_bad)), 4) if conf_bad else None,
            "mean_seg_len_gt_vis_anchor": round(float(np.mean(seg_good)), 2) if seg_good else None,
            "mean_seg_len_gt_occ_anchor": round(float(np.mean(seg_bad)), 2) if seg_bad else None,
            "mean_return_err_gt_vis_anchor_px": round(float(np.mean(ret_good)), 3) if ret_good else None,
            "mean_return_err_gt_occ_anchor_px": round(float(np.mean(ret_bad)), 3) if ret_bad else None,
            "mean_fb_dist_on_gt_vis_px": round(float(np.mean(fb_vis)), 3) if fb_vis else None,
            "total_false_occ_flips": int(false_occ_total),
            "false_occ_from_occluded_anchor": int(false_occ_from_bad_anchor),
            "false_occ_from_visible_anchor": int(false_occ_from_good_anchor),
            "total_true_occ_flips": int(true_occ_total),
        }
    return summary


def run_split_inference_cache(
    model: torch.nn.Module,
    davis_dict: Dict[str, Any],
    video_names: List[str],
    device: torch.device,
    stable_cfg: Dict[str, Any],
    selective_cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Menjalankan inferensi maju sekali per video, lalu melacak balik untuk:
    - last_visible (jangkar lama)
    - stable_segment (jangkar stabil)
    - oracle_gt_fwd (diagnostik batas atas, koordinat maju)
    - oracle_gt_coords (diagnostik batas atas, koordinat GT)
    - (opsional) selective_stable (hanya melacak balik subset track meragukan, ukur waktu GPU nyata!)
    """
    cache: List[Dict[str, Any]] = []
    for idx_v, vname in enumerate(video_names, start=1):
        sample = davis_dict[vname]
        video_np = decode_davis_video(sample["video"], target_hw=(256, 256))
        points_norm = np.asarray(sample["points"], dtype=np.float32)
        occluded = np.asarray(sample["occluded"], dtype=bool)
        queries_np, gt_tracks, gt_occ, q_frames = sample_first_queries(points_norm, occluded, target_hw=(256, 256))

        video_t = torch.from_numpy(video_np).permute(0, 3, 1, 2).float().unsqueeze(0).to(device)
        queries_t = torch.from_numpy(queries_np).float().unsqueeze(0).to(device)
        gt_occ_t = torch.from_numpy(gt_occ).to(device)
        gt_tracks_t = torch.from_numpy(gt_tracks).to(device)

        # 1. Forward pass sekali
        fwd_out = run_cotracker3_forward_only(model, video_t, queries_t, grid_size_support=0, backward_tracking=True)

        # 2. Jangkar lama (last_visible)
        a_last = select_anchors(
            fwd_out,
            strategy="last_visible",
            min_seg_len=stable_cfg["min_seg_len"],
            min_vis_prob=stable_cfg["min_vis_prob"],
            min_conf_prob=stable_cfg["min_conf_prob"],
            max_speed_px=stable_cfg["max_speed_px"],
        )
        fb_last = run_backward_from_anchors(model, video_t, fwd_out, a_last)

        # 3. Jangkar stabil (stable_segment)
        a_stable = select_anchors(
            fwd_out,
            strategy="stable_segment",
            min_seg_len=stable_cfg["min_seg_len"],
            min_vis_prob=stable_cfg["min_vis_prob"],
            min_conf_prob=stable_cfg["min_conf_prob"],
            max_speed_px=stable_cfg["max_speed_px"],
        )
        fb_stable = run_backward_from_anchors(model, video_t, fwd_out, a_stable)

        # 4. Oracle GT (koordinat maju) & Oracle GT (koordinat GT)
        a_oracle_fwd = select_anchors(
            fwd_out,
            strategy="oracle_gt_fwd",
            min_seg_len=stable_cfg["min_seg_len"],
            min_vis_prob=stable_cfg["min_vis_prob"],
            min_conf_prob=stable_cfg["min_conf_prob"],
            max_speed_px=stable_cfg["max_speed_px"],
            gt_occluded=gt_occ_t,
            gt_tracks=gt_tracks_t,
        )
        fb_oracle_fwd = run_backward_from_anchors(model, video_t, fwd_out, a_oracle_fwd)

        a_oracle_gt = select_anchors(
            fwd_out,
            strategy="oracle_gt_coords",
            min_seg_len=stable_cfg["min_seg_len"],
            min_vis_prob=stable_cfg["min_vis_prob"],
            min_conf_prob=stable_cfg["min_conf_prob"],
            max_speed_px=stable_cfg["max_speed_px"],
            gt_occluded=gt_occ_t,
            gt_tracks=gt_tracks_t,
        )
        fb_oracle_gt = run_backward_from_anchors(model, video_t, fwd_out, a_oracle_gt)

        # 5. Uji balik selektif hemat biaya (jika dikonfigurasi)
        fb_selective = None
        if selective_cfg is not None:
            uncert_mask = select_uncertain_tracks(
                fwd_out,
                conf_uncert_thr=selective_cfg["uncert_thr"],
                vis_uncert_thr=selective_cfg.get("vis_uncert_thr", 0.97),
                mode=selective_cfg["mode"],
            )
            fb_selective = run_backward_from_anchors(
                model, video_t, fwd_out, a_stable, active_track_mask=uncert_mask
            )

        # Pindahkan tensor ke CPU untuk hemat VRAM
        def _to_cpu(obj: Optional[ForwardBackwardOutput]) -> Optional[ForwardBackwardOutput]:
            if obj is None:
                return None
            return ForwardBackwardOutput(
                tracks_forward=obj.tracks_forward.cpu(),
                visibility_forward=obj.visibility_forward.cpu(),
                vis_prob_forward=obj.vis_prob_forward.cpu() if obj.vis_prob_forward is not None else None,
                conf_prob_forward=obj.conf_prob_forward.cpu() if obj.conf_prob_forward is not None else None,
                query_frames=obj.query_frames.cpu() if obj.query_frames is not None else None,
                tracks_backward=obj.tracks_backward.cpu() if obj.tracks_backward is not None else None,
                fb_distance_px=obj.fb_distance_px.cpu() if obj.fb_distance_px is not None else None,
                valid_mask=obj.valid_mask.cpu() if obj.valid_mask is not None else None,
                anchor_frames=obj.anchor_frames.cpu() if obj.anchor_frames is not None else None,
                has_valid_anchor=obj.has_valid_anchor.cpu() if obj.has_valid_anchor is not None else None,
                processed_track_mask=obj.processed_track_mask.cpu() if obj.processed_track_mask is not None else None,
                anchor_return_err_px=obj.anchor_return_err_px.cpu() if obj.anchor_return_err_px is not None else None,
                anchor_vis_prob=obj.anchor_vis_prob.cpu() if obj.anchor_vis_prob is not None else None,
                anchor_conf_prob=obj.anchor_conf_prob.cpu() if obj.anchor_conf_prob is not None else None,
                stable_seg_len=obj.stable_seg_len.cpu() if obj.stable_seg_len is not None else None,
                anchor_local_speed=obj.anchor_local_speed.cpu() if obj.anchor_local_speed is not None else None,
                forward_time_sec=obj.forward_time_sec,
                backward_time_sec=obj.backward_time_sec,
            )

        rec = {
            "video": vname,
            "num_frames": int(video_np.shape[0]),
            "num_points": int(len(queries_np)),
            "gt_tracks": gt_tracks,
            "gt_occ": gt_occ,
            "q_frames": q_frames,
            "fb_last": _to_cpu(fb_last),
            "fb_stable": _to_cpu(fb_stable),
            "fb_oracle_fwd": _to_cpu(fb_oracle_fwd),
            "fb_oracle_gt": _to_cpu(fb_oracle_gt),
            "fb_selective": _to_cpu(fb_selective),
        }
        cache.append(rec)

        sel_str = ""
        if fb_selective is not None:
            k_proc = int(fb_selective.processed_track_mask.sum().item())
            sel_str = f" | Sel={k_proc}/{len(queries_np)} ({fb_selective.backward_time_sec:.2f}s)"
        print(
            f"  [{idx_v:02d}/{len(video_names)}] {vname:<20} T={video_np.shape[0]:3d} N={len(queries_np):2d} "
            f"| Fwd={fwd_out.forward_time_sec:.2f}s LastBwd={fb_last.backward_time_sec:.2f}s "
            f"StabBwd={fb_stable.backward_time_sec:.2f}s{sel_str}"
        )
        del video_t, queries_t, gt_occ_t, gt_tracks_t
        torch.cuda.empty_cache()

    return cache


def eval_method_on_cache(
    cache: List[Dict[str, Any]],
    fb_key: str,
    rule_kwargs: Dict[str, Any],
    uses_backward: bool = True,
) -> Dict[str, Any]:
    """Mengevaluasi satu konfigurasi metode pada cache clip lengkap dengan biaya & metrik rinci."""
    per_vid = []
    pred_occ_list = []
    fwd_times, bwd_times, frame_counts = [], [], []
    proc_tracks_tot = 0
    all_tracks_tot = 0

    for c in cache:
        fb_obj: ForwardBackwardOutput = c[fb_key]
        pred_tracks_np = fb_obj.tracks_forward[0].permute(1, 0, 2).numpy()  # (N, T, 2)
        base_occ_np = (~fb_obj.visibility_forward[0]).permute(1, 0).numpy()

        t_p0 = time.perf_counter()
        _, vis_corr_t = apply_fb_visibility_rule(fb_obj, **rule_kwargs)
        post_time = time.perf_counter() - t_p0

        pred_occ_np = (~vis_corr_t[0]).permute(1, 0).numpy()
        pred_occ_list.append(pred_occ_np)

        m = compute_detailed_metrics(
            c["q_frames"], c["gt_occ"], c["gt_tracks"], pred_occ_np, pred_tracks_np, base_occluded=base_occ_np
        )
        bwd_t = (fb_obj.backward_time_sec + post_time) if uses_backward else post_time
        m["video"] = c["video"]
        m["num_frames"] = c["num_frames"]
        m["forward_time_sec"] = round(fb_obj.forward_time_sec, 4)
        m["extra_time_sec"] = round(bwd_t, 4)
        m["total_time_sec"] = round(fb_obj.forward_time_sec + bwd_t, 4)

        n_pts = c["num_points"]
        all_tracks_tot += n_pts
        if uses_backward and fb_obj.processed_track_mask is not None:
            k_p = int(fb_obj.processed_track_mask.sum().item())
        else:
            k_p = 0
        proc_tracks_tot += k_p
        m["processed_tracks"] = k_p

        per_vid.append(m)
        fwd_times.append(fb_obj.forward_time_sec)
        bwd_times.append(bwd_t)
        frame_counts.append(c["num_frames"])

    agg = aggregate_video_metrics(per_vid)
    tot_fwd = float(np.sum(fwd_times))
    tot_extra = float(np.sum(bwd_times))
    tot_frames = int(np.sum(frame_counts))

    cost = {
        "mean_fwd_sec_per_video": round(float(np.mean(fwd_times)), 3),
        "mean_extra_sec_per_video": round(float(np.mean(bwd_times)), 3),
        "mean_total_sec_per_video": round(float(np.mean(fwd_times) + np.mean(bwd_times)), 3),
        "ms_per_frame": round(((tot_fwd + tot_extra) / max(tot_frames, 1)) * 1000.0, 2),
        "overhead_ratio": round((tot_fwd + tot_extra) / max(tot_fwd, 1e-9), 2),
        "processed_tracks": int(proc_tracks_tot),
        "total_tracks": int(all_tracks_tot),
        "processed_tracks_pct": round((proc_tracks_tot / max(all_tracks_tot, 1)) * 100.0, 2),
    }

    regimes = evaluate_occlusion_regimes(cache, pred_occ_list)
    return {
        "summary": agg,
        "cost": cost,
        "regimes": regimes,
        "per_video": per_vid,
        "pred_occ_list": pred_occ_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Eksperimen Lengkap P13 (Revisi Tahap 2 + Tahap 3)")
    parser.add_argument("--davis_pkl", type=str, default="data/tapvid_davis/tapvid_davis/tapvid_davis.pkl")
    parser.add_argument("--cotracker_repo", type=str, default="co-tracker")
    parser.add_argument("--output_dir", type=str, default="outputs_tahap3")
    parser.add_argument("--val_count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env_info = get_env_info(args.cotracker_repo)
    print("=== Lingkungan Eksperimen ===")
    print(json.dumps(env_info, indent=2))

    print("\nMemuat dataset TAP-Vid DAVIS...")
    with open(args.davis_pkl, "rb") as f:
        davis_dict = pickle.load(f)

    val_names, test_names = split_davis_videos(list(davis_dict.keys()), val_count=args.val_count, seed=args.seed)
    print(f"Val ({len(val_names)}): {val_names}")
    print(f"Test ({len(test_names)}): {test_names}")

    print("\nMemuat model cotracker3_offline...")
    model = torch.hub.load(args.cotracker_repo, "cotracker3_offline", source="local").to(device).eval()

    # Warmup GPU 1 kali agar pengukuran waktu video pertama tidak bias inisialisasi CUDA
    print("Warmup CUDA...")
    w_sample = davis_dict[val_names[0]]
    w_vid = decode_davis_video(w_sample["video"][:8], target_hw=(256, 256))
    w_q = np.array([[0.0, 128.0, 128.0]], dtype=np.float32)
    with torch.no_grad():
        _ = run_cotracker3_forward_only(
            model,
            torch.from_numpy(w_vid).permute(0, 3, 1, 2).float().unsqueeze(0).to(device),
            torch.from_numpy(w_q).unsqueeze(0).to(device),
        )
    torch.cuda.empty_cache()

    # =========================================================================
    # FASE 1: REVISI TAHAP 2 — VALIDASI (10 VIDEO, seed=42)
    # =========================================================================
    print("\n" + "=" * 72)
    print("FASE 1: VALIDASI (10 VIDEO) — REVISI TAHAP 2, AUDIT JANGKAR, & KALIBRASI")
    print("=" * 72)

    # Konfigurasi jangkar stabil awal (kestabilan confidence & gerak lokal)
    stable_cfg = {
        "min_seg_len": 5,
        "min_vis_prob": 0.95,
        "min_conf_prob": 0.80,
        "max_speed_px": 15.0,
    }
    val_cache = run_split_inference_cache(model, davis_dict, val_names, device, stable_cfg)

    # 1A. Baseline resmi
    val_base = eval_method_on_cache(val_cache, "fb_last", {"mode": "baseline"}, uses_backward=False)
    print(f"\n[VAL] Baseline CoTracker3: AJ={val_base['summary']['AJ']:.2f}% | OA={val_base['summary']['OA']:.2f}% | "
          f"d_vis={val_base['summary']['delta_vis_avg']:.2f}% | OccP={val_base['summary']['occ_precision']:.2f}% | "
          f"OccR={val_base['summary']['occ_recall']:.2f}% | FO={val_base['summary']['false_occ_rate']:.2f}% | "
          f"Time={val_base['cost']['mean_total_sec_per_video']:.3f}s/vid")

    # 1B. Pembanding murah: Kalibrasi threshold visibility bawaan (vis_prob & vis_prob*conf_prob)
    vis_thr_grid = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97, 0.98, 0.99]
    vc_thr_grid = [0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

    val_thr_vis_sweep = []
    for thr in vis_thr_grid:
        res = eval_method_on_cache(val_cache, "fb_last", {"mode": "threshold_vis", "vis_threshold": thr}, uses_backward=False)
        val_thr_vis_sweep.append({"threshold": thr, **res["summary"], "cost": res["cost"]})
    best_vis_thr = max(val_thr_vis_sweep, key=lambda r: (r["AJ"], r["OA"]))

    val_thr_vc_sweep = []
    for thr in vc_thr_grid:
        res = eval_method_on_cache(val_cache, "fb_last", {"mode": "threshold_vis_conf", "vis_threshold": thr}, uses_backward=False)
        val_thr_vc_sweep.append({"threshold": thr, **res["summary"], "cost": res["cost"]})
    best_vc_thr = max(val_thr_vc_sweep, key=lambda r: (r["AJ"], r["OA"]))

    print(f"[VAL] Pembanding Murah (vis_prob > {best_vis_thr['threshold']:.2f}): AJ={best_vis_thr['AJ']:.2f}% | OA={best_vis_thr['OA']:.2f}%")
    print(f"[VAL] Pembanding Murah (vis*conf > {best_vc_thr['threshold']:.2f}): AJ={best_vc_thr['AJ']:.2f}% | OA={best_vc_thr['OA']:.2f}%")

    # 1C. Sapuan ambang tau pada Jangkar Lama (1-bingkai & 2-bingkai), Jangkar Stabil, dan Oracle
    tau_grid = [3.0, 5.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0]
    val_fb_sweep = []
    for tau in tau_grid:
        r_l1 = eval_method_on_cache(val_cache, "fb_last", {"mode": "one_frame", "threshold_px": tau})
        r_l2 = eval_method_on_cache(val_cache, "fb_last", {"mode": "two_consecutive", "threshold_px": tau})
        r_s2 = eval_method_on_cache(val_cache, "fb_stable", {"mode": "two_consecutive", "threshold_px": tau})
        r_of2 = eval_method_on_cache(val_cache, "fb_oracle_fwd", {"mode": "two_consecutive", "threshold_px": tau})
        r_og2 = eval_method_on_cache(val_cache, "fb_oracle_gt", {"mode": "two_consecutive", "threshold_px": tau})
        val_fb_sweep.append({
            "tau": tau,
            "last_1f": r_l1["summary"],
            "last_2c": r_l2["summary"],
            "stable_2c": r_s2["summary"],
            "oracle_fwd_2c": r_of2["summary"],
            "oracle_gt_2c": r_og2["summary"],
        })
        print(
            f"  tau={tau:4.1f}px | Last1f AJ={r_l1['summary']['AJ']:.2f} OA={r_l1['summary']['OA']:.2f} | "
            f"Last2c AJ={r_l2['summary']['AJ']:.2f} OA={r_l2['summary']['OA']:.2f} | "
            f"Stab2c AJ={r_s2['summary']['AJ']:.2f} OA={r_s2['summary']['OA']:.2f} | "
            f"OracFwd AJ={r_of2['summary']['AJ']:.2f} OA={r_of2['summary']['OA']:.2f} | "
            f"OracGT AJ={r_og2['summary']['AJ']:.2f} OA={r_og2['summary']['OA']:.2f}"
        )

    # Pilih tau terbaik untuk last_2c (sesuai Tahap 2 dalam rentang [3..16] dan juga [3..24])
    best_last_2c_16 = max([r for r in val_fb_sweep if r["tau"] <= 16.0], key=lambda r: (r["last_2c"]["AJ"], r["last_2c"]["OA"]))
    best_last_2c = max(val_fb_sweep, key=lambda r: (r["last_2c"]["AJ"], r["last_2c"]["OA"]))
    best_stable_2c = max(val_fb_sweep, key=lambda r: (r["stable_2c"]["AJ"], r["stable_2c"]["OA"]))
    best_oracle_fwd = max(val_fb_sweep, key=lambda r: (r["oracle_fwd_2c"]["AJ"], r["oracle_fwd_2c"]["OA"]))
    best_oracle_gt = max(val_fb_sweep, key=lambda r: (r["oracle_gt_2c"]["AJ"], r["oracle_gt_2c"]["OA"]))

    # 1D. Audit Lokasi Jangkar per track pada validasi (tau = 5.0 dan tau = 16.0 untuk diagnosis jelas)
    audit_rows_tau5 = []
    audit_rows_tau16 = []
    for c in val_cache:
        audit_rows_tau5.extend(build_anchor_audit_rows(c, 5.0, c["fb_last"], c["fb_stable"], c["fb_oracle_fwd"]))
        audit_rows_tau16.extend(build_anchor_audit_rows(c, 16.0, c["fb_last"], c["fb_stable"], c["fb_oracle_fwd"]))

    for fname, arows in (("val_anchor_audit_tau5.csv", audit_rows_tau5), ("val_anchor_audit_tau16.csv", audit_rows_tau16)):
        with open(out_dir / fname, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(arows[0].keys()))
            writer.writeheader()
            writer.writerows(arows)

    audit_summary_tau5 = summarize_anchor_audit(audit_rows_tau5)
    audit_summary_tau16 = summarize_anchor_audit(audit_rows_tau16)
    print("\n=== AUDIT LOKASI JANGKAR (VALIDASI 10 VIDEO, tau=5px & tau=16px) ===")
    print("tau=5px :", json.dumps(audit_summary_tau5, indent=2))
    print("tau=16px:", json.dumps(audit_summary_tau16, indent=2))

    # 1E. Kalibrasi Jangkar Stabil + Gating/Abstention pada validasi
    # Menguji kombinasi (tau, gate_return_err_px, gate_frame_vc_max)
    print("\n=== KALIBRASI JANGKAR STABIL + GATING/ABSTENTION (VALIDASI) ===")
    gated_sweep = []
    for tau in [5.0, 8.0, 10.0, 12.0, 16.0]:
        for ret_gate in [2.0, 4.0, 6.0, 10.0, None]:
            for vc_gate in [0.50, 0.65, 0.75, 0.85, 0.90, None]:
                if ret_gate is None and vc_gate is None:
                    continue
                res = eval_method_on_cache(
                    val_cache,
                    "fb_stable",
                    {
                        "mode": "two_consecutive_gated",
                        "threshold_px": tau,
                        "gate_return_err_px": ret_gate,
                        "gate_frame_vc_max": vc_gate,
                    },
                )
                s = res["summary"]
                gated_sweep.append({
                    "tau": tau,
                    "gate_return_err_px": ret_gate,
                    "gate_frame_vc_max": vc_gate,
                    "AJ": s["AJ"],
                    "OA": s["OA"],
                    "occ_precision": s["occ_precision"],
                    "occ_recall": s["occ_recall"],
                    "occ_f1": s["occ_f1"],
                    "false_occ_rate": s["false_occ_rate"],
                    "flip_total": s["flip_total"],
                    "flip_correct": s["flip_correct"],
                    "flip_false": s["flip_false"],
                })

    # Urutkan berdasarkan (AJ, OA, flip_correct - flip_false) — pilih yang benar-benar aktif bila ada peningkatan!
    gated_active = [r for r in gated_sweep if r["flip_total"] > 0]
    best_gated = max(gated_active, key=lambda r: (r["AJ"], r["OA"], r["flip_correct"] - r["flip_false"]))
    # Juga cari yang memiliki vc_gate terdefinisi (untuk bisa dijalankan secara selektif hemat biaya!)
    gated_with_vc = [r for r in gated_active if r["gate_frame_vc_max"] is not None]
    best_gated_sel = max(gated_with_vc, key=lambda r: (r["AJ"], r["OA"], r["flip_correct"] - r["flip_false"]))

    print("Top-5 Gated (validasi):")
    for r in sorted(gated_active, key=lambda x: (x["AJ"], x["OA"], x["occ_f1"]), reverse=True)[:5]:
        print(
            f"  tau={r['tau']:4.1f} ret<={str(r['gate_return_err_px']):>4} vc<{str(r['gate_frame_vc_max']):>4} | "
            f"AJ={r['AJ']:.2f} OA={r['OA']:.2f} F1={r['occ_f1']:.2f} | "
            f"Flips={r['flip_total']} (ok={r['flip_correct']}, false={r['flip_false']})"
        )
    print("Terpilih untuk Uji Balik Selektif:", best_gated_sel)

    # Uji juga Oracle + Gated (diagnostik: apakah oracle + gating lebih baik lagi?)
    best_oracle_gated_res = eval_method_on_cache(
        val_cache,
        "fb_oracle_fwd",
        {
            "mode": "two_consecutive_gated",
            "threshold_px": best_gated_sel["tau"],
            "gate_return_err_px": best_gated_sel["gate_return_err_px"],
            "gate_frame_vc_max": best_gated_sel["gate_frame_vc_max"],
        },
    )
    print(f"[VAL] Diagnostik Oracle+Gated: AJ={best_oracle_gated_res['summary']['AJ']:.2f}% | "
          f"OA={best_oracle_gated_res['summary']['OA']:.2f}% | "
          f"Flips={best_oracle_gated_res['summary']['flip_total']} "
          f"(ok={best_oracle_gated_res['summary']['flip_correct']}, false={best_oracle_gated_res['summary']['flip_false']})")

    # Jalankan pengukuran waktu NYATA uji balik selektif di validasi
    selective_cfg = {
        "mode": "vis_conf",
        "uncert_thr": float(best_gated_sel["gate_frame_vc_max"]),
    }
    print(f"\nMengukur waktu nyata Uji Balik Selektif (vc < {selective_cfg['uncert_thr']}) pada 10 video validasi...")
    for c in val_cache:
        sample = davis_dict[c["video"]]
        video_np = decode_davis_video(sample["video"], target_hw=(256, 256))
        video_t = torch.from_numpy(video_np).permute(0, 3, 1, 2).float().unsqueeze(0).to(device)
        fwd_re = ForwardInferenceOutput(
            tracks_forward=c["fb_stable"].tracks_forward.to(device),
            vis_bool_forward=c["fb_stable"].visibility_forward.to(device),
            vis_prob_forward=c["fb_stable"].vis_prob_forward.to(device),
            conf_prob_forward=c["fb_stable"].conf_prob_forward.to(device),
            query_frames=c["fb_stable"].query_frames.to(device),
            forward_time_sec=c["fb_stable"].forward_time_sec,
        )
        a_stab = select_anchors(fwd_re, strategy="stable_segment", **stable_cfg)
        u_mask = select_uncertain_tracks(fwd_re, conf_uncert_thr=selective_cfg["uncert_thr"], mode="vis_conf")
        fb_sel = run_backward_from_anchors(model, video_t, fwd_re, a_stab, active_track_mask=u_mask)
        c["fb_selective"] = ForwardBackwardOutput(
            tracks_forward=fb_sel.tracks_forward.cpu(),
            visibility_forward=fb_sel.visibility_forward.cpu(),
            vis_prob_forward=fb_sel.vis_prob_forward.cpu(),
            conf_prob_forward=fb_sel.conf_prob_forward.cpu(),
            query_frames=fb_sel.query_frames.cpu(),
            tracks_backward=fb_sel.tracks_backward.cpu(),
            fb_distance_px=fb_sel.fb_distance_px.cpu(),
            valid_mask=fb_sel.valid_mask.cpu(),
            anchor_frames=fb_sel.anchor_frames.cpu(),
            has_valid_anchor=fb_sel.has_valid_anchor.cpu(),
            processed_track_mask=fb_sel.processed_track_mask.cpu(),
            anchor_return_err_px=fb_sel.anchor_return_err_px.cpu(),
            anchor_vis_prob=fb_sel.anchor_vis_prob.cpu(),
            anchor_conf_prob=fb_sel.anchor_conf_prob.cpu(),
            stable_seg_len=fb_sel.stable_seg_len.cpu(),
            anchor_local_speed=fb_sel.anchor_local_speed.cpu(),
            forward_time_sec=fb_sel.forward_time_sec,
            backward_time_sec=fb_sel.backward_time_sec,
        )
        del video_t
        torch.cuda.empty_cache()

    val_sel_res = eval_method_on_cache(
        val_cache,
        "fb_selective",
        {
            "mode": "two_consecutive_gated",
            "threshold_px": best_gated_sel["tau"],
            "gate_return_err_px": best_gated_sel["gate_return_err_px"],
            "gate_frame_vc_max": best_gated_sel["gate_frame_vc_max"],
        },
        uses_backward=True,
    )
    print(f"[VAL] Selective Stable+Gated: AJ={val_sel_res['summary']['AJ']:.2f}% | OA={val_sel_res['summary']['OA']:.2f}% | "
          f"Tracks={val_sel_res['cost']['processed_tracks']}/{val_sel_res['cost']['total_tracks']} "
          f"({val_sel_res['cost']['processed_tracks_pct']:.1f}%) | "
          f"Time={val_sel_res['cost']['mean_total_sec_per_video']:.3f}s/vid (overhead {val_sel_res['cost']['overhead_ratio']:.2f}x)")

    # Kunci seluruh hiperparameter dari validasi untuk Tahap 3 (20 video test)
    locked_hparams = {
        "cheap_vis_thr": float(best_vis_thr["threshold"]),
        "cheap_vc_thr": float(best_vc_thr["threshold"]),
        "tau_last_tahap2": float(best_last_2c_16["tau"]),
        "tau_last_best": float(best_last_2c["tau"]),
        "tau_stable_best": float(best_stable_2c["tau"]),
        "tau_oracle_fwd_best": float(best_oracle_fwd["tau"]),
        "tau_oracle_gt_best": float(best_oracle_gt["tau"]),
        "stable_anchor_cfg": stable_cfg,
        "gated_cfg": {
            "tau": float(best_gated_sel["tau"]),
            "gate_return_err_px": best_gated_sel["gate_return_err_px"],
            "gate_frame_vc_max": float(best_gated_sel["gate_frame_vc_max"]),
        },
        "selective_cfg": selective_cfg,
    }
    print("\n=== HIPERPARAMETER TERKUNCI DARI VALIDASI ===")
    print(json.dumps(locked_hparams, indent=2))

    # =========================================================================
    # FASE 2: EVALUASI FINAL TAHAP 3 — SUBSET UJI (20 VIDEO TERPISAH)
    # =========================================================================
    print("\n" + "=" * 72)
    print("FASE 2: EVALUASI FINAL TAHAP 3 PADA 20 VIDEO UJI TERPISAH")
    print("=" * 72)

    test_cache = run_split_inference_cache(
        model, davis_dict, test_names, device, stable_cfg, selective_cfg=selective_cfg
    )

    # Audit jangkar juga pada 20 video uji (untuk verifikasi konsistensi fenomena)
    test_audit_rows = []
    for c in test_cache:
        test_audit_rows.extend(
            build_anchor_audit_rows(
                c, locked_hparams["tau_last_tahap2"], c["fb_last"], c["fb_stable"], c["fb_oracle_fwd"]
            )
        )
    test_audit_summary = summarize_anchor_audit(test_audit_rows)

    # Daftar seluruh metode yang dievaluasi pada 20 video uji (protokol & rentang evaluasi identik)
    tau_t2 = locked_hparams["tau_last_tahap2"]
    g_cfg = locked_hparams["gated_cfg"]

    method_specs = [
        ("baseline", "CoTracker3 Asli (Baseline, vis > 0.90)", "fb_last", {"mode": "baseline"}, False),
        ("cheap_vis_thr", f"Pembanding Murah: Kalibrasi vis > {locked_hparams['cheap_vis_thr']:.2f}", "fb_last",
         {"mode": "threshold_vis", "vis_threshold": locked_hparams["cheap_vis_thr"]}, False),
        ("cheap_vc_thr", f"Pembanding Murah: Kalibrasi vis*conf > {locked_hparams['cheap_vc_thr']:.2f}", "fb_last",
         {"mode": "threshold_vis_conf", "vis_threshold": locked_hparams["cheap_vc_thr"]}, False),
        ("last_1f_t5", "Jangkar Lama + 1-Bingkai (tau=5 px)", "fb_last",
         {"mode": "one_frame", "threshold_px": 5.0}, True),
        ("last_2c_t5", "Jangkar Lama + 2-Bingkai (tau=5 px)", "fb_last",
         {"mode": "two_consecutive", "threshold_px": 5.0}, True),
        ("last_1f_val", f"Jangkar Lama + 1-Bingkai (tau={tau_t2:.0f} px)", "fb_last",
         {"mode": "one_frame", "threshold_px": tau_t2}, True),
        ("last_2c_val", f"Jangkar Lama + 2-Bingkai (tau={tau_t2:.0f} px)", "fb_last",
         {"mode": "two_consecutive", "threshold_px": tau_t2}, True),
        ("stable_2c_val", f"Jangkar Stabil + 2-Bingkai (tau={tau_t2:.0f} px)", "fb_stable",
         {"mode": "two_consecutive", "threshold_px": tau_t2}, True),
        ("stable_gated_full", f"Jangkar Stabil + Gating/Abstention (Semua Track, tau={g_cfg['tau']:.0f} px)", "fb_stable",
         {"mode": "two_consecutive_gated", "threshold_px": g_cfg["tau"],
          "gate_return_err_px": g_cfg["gate_return_err_px"],
          "gate_frame_vc_max": g_cfg["gate_frame_vc_max"]}, True),
        ("stable_gated_selective", f"Jangkar Stabil + Gating + Uji Balik Selektif (tau={g_cfg['tau']:.0f} px)", "fb_selective",
         {"mode": "two_consecutive_gated", "threshold_px": g_cfg["tau"],
          "gate_return_err_px": g_cfg["gate_return_err_px"],
          "gate_frame_vc_max": g_cfg["gate_frame_vc_max"]}, True),
        ("oracle_fwd_2c", f"[Diagnostik] Oracle Anchor (Koord. Maju, tau={tau_t2:.0f} px)", "fb_oracle_fwd",
         {"mode": "two_consecutive", "threshold_px": tau_t2}, True),
        ("oracle_gt_2c", f"[Diagnostik] Oracle Anchor (Koord. GT, tau={tau_t2:.0f} px)", "fb_oracle_gt",
         {"mode": "two_consecutive", "threshold_px": tau_t2}, True),
        ("oracle_fwd_gated", f"[Diagnostik] Oracle Anchor + Gating (tau={g_cfg['tau']:.0f} px)", "fb_oracle_fwd",
         {"mode": "two_consecutive_gated", "threshold_px": g_cfg["tau"],
          "gate_return_err_px": g_cfg["gate_return_err_px"],
          "gate_frame_vc_max": g_cfg["gate_frame_vc_max"]}, True),
    ]

    test_results: Dict[str, Any] = {}
    base_aj_list, base_oa_list, base_f1_list = [], [], []

    print("\n================ HASIL FINAL 20 VIDEO UJI (TAP-VID DAVIS) ================")
    for key, label, fb_key, r_kwargs, uses_bwd in method_specs:
        res = eval_method_on_cache(test_cache, fb_key, r_kwargs, uses_backward=uses_bwd)
        if key == "baseline":
            base_aj_list = [r["AJ"] for r in res["per_video"]]
            base_oa_list = [r["OA"] for r in res["per_video"]]
            base_f1_list = [r["occ_f1"] for r in res["per_video"]]

        boot_aj = bootstrap_paired_diff([r["AJ"] for r in res["per_video"]], base_aj_list, seed=args.seed)
        boot_oa = bootstrap_paired_diff([r["OA"] for r in res["per_video"]], base_oa_list, seed=args.seed)
        boot_f1 = bootstrap_paired_diff([r["occ_f1"] for r in res["per_video"]], base_f1_list, seed=args.seed)

        s = res["summary"]
        c = res["cost"]
        test_results[key] = {
            "label": label,
            "summary": s,
            "cost": c,
            "bootstrap_vs_baseline": {
                "delta_AJ": boot_aj,
                "delta_OA": boot_oa,
                "delta_occ_f1": boot_f1,
            },
            "regimes": res["regimes"],
            "per_video": res["per_video"],
        }
        print(
            f"{key:<24} | AJ={s['AJ']:5.2f} ({boot_aj['mean_diff']:+5.2f} [{boot_aj['ci95_low']:+5.2f},{boot_aj['ci95_high']:+5.2f}]) | "
            f"OA={s['OA']:5.2f} | OccP={s['occ_precision']:5.2f} OccR={s['occ_recall']:5.2f} F1={s['occ_f1']:5.2f} | "
            f"FO={s['false_occ_rate']:4.2f}% | Flips={s['flip_total']:4d} (ok={s['flip_correct']:3d},err={s['flip_false']:4d}) | "
            f"Time={c['mean_total_sec_per_video']:.3f}s ({c['overhead_ratio']:.2f}x, trk={c['processed_tracks_pct']:5.1f}%)"
        )

    # Cari contoh kasus BERHASIL dan kasus GAGAL terbaik pada 20 video uji untuk visualisasi
    case_records = []
    for c_idx, c in enumerate(test_cache):
        fb_l = c["fb_last"]
        fb_s = c["fb_stable"]
        fb_o = c["fb_oracle_fwd"]
        gt_occ = c["gt_occ"]
        q_frames = c["q_frames"]
        vis_base = fb_l.visibility_forward[0].permute(1, 0).numpy()
        _, v_l2 = apply_fb_visibility_rule(fb_l, threshold_px=tau_t2, mode="two_consecutive")
        _, v_sg = apply_fb_visibility_rule(
            fb_s,
            mode="two_consecutive_gated",
            threshold_px=g_cfg["tau"],
            gate_return_err_px=g_cfg["gate_return_err_px"],
            gate_frame_vc_max=g_cfg["gate_frame_vc_max"],
        )
        v_l2_np = v_l2[0].permute(1, 0).numpy()
        v_sg_np = v_sg[0].permute(1, 0).numpy()

        N, T = gt_occ.shape
        for i in range(N):
            tq = int(q_frames[i])
            ev = np.arange(T) > tq
            fl_sg = vis_base[i] & (~v_sg_np[i]) & ev
            fl_l2 = vis_base[i] & (~v_l2_np[i]) & ev
            sg_ok = int((fl_sg & gt_occ[i]).sum())
            sg_err = int((fl_sg & (~gt_occ[i])).sum())
            l2_ok = int((fl_l2 & gt_occ[i]).sum())
            l2_err = int((fl_l2 & (~gt_occ[i])).sum())
            case_records.append({
                "clip_idx": c_idx,
                "video": c["video"],
                "track_id": i,
                "t_query": tq,
                "num_frames": T,
                "sg_ok": sg_ok,
                "sg_err": sg_err,
                "l2_ok": l2_ok,
                "l2_err": l2_err,
                "anchor_last": int(fb_l.anchor_frames[i].item()),
                "anchor_stable": int(fb_s.anchor_frames[i].item()),
                "anchor_oracle": int(fb_o.anchor_frames[i].item()),
                "last_gt_vis": bool(not gt_occ[i, int(fb_l.anchor_frames[i].item())]),
                "stable_gt_vis": bool(not gt_occ[i, int(fb_s.anchor_frames[i].item())]),
                "ret_err_last": float(fb_l.anchor_return_err_px[i].item()),
                "ret_err_stable": float(fb_s.anchor_return_err_px[i].item()),
                "gt_occ_total": int((gt_occ[i] & ev).sum()),
            })

    # Simpan jejak detail untuk beberapa kandidat kasus berhasil, gagal, dan penyelamatan anchor drift
    top_success = sorted(case_records, key=lambda r: (r["sg_ok"] - r["sg_err"], r["sg_ok"], -r["sg_err"]), reverse=True)[:5]
    top_saved_drift = sorted(case_records, key=lambda r: (r["l2_err"] - r["sg_err"], not r["last_gt_vis"]), reverse=True)[:5]
    top_failure_sg = sorted(case_records, key=lambda r: (r["sg_err"], -r["sg_ok"]), reverse=True)[:5]
    top_failure_l2 = sorted(case_records, key=lambda r: (r["l2_err"], -r["l2_ok"]), reverse=True)[:5]

    selected_traces = {}
    for tag, cand_list in (
        ("success_sg", top_success[:2]),
        ("saved_drift", top_saved_drift[:2]),
        ("failure_sg", top_failure_sg[:2]),
        ("failure_l2", top_failure_l2[:2]),
    ):
        for rank, rec in enumerate(cand_list):
            c = test_cache[rec["clip_idx"]]
            i = rec["track_id"]
            fb_l = c["fb_last"]
            fb_s = c["fb_stable"]
            fb_o = c["fb_oracle_fwd"]
            _, v_l2 = apply_fb_visibility_rule(fb_l, threshold_px=tau_t2, mode="two_consecutive")
            _, v_l1 = apply_fb_visibility_rule(fb_l, threshold_px=tau_t2, mode="one_frame")
            _, v_sg = apply_fb_visibility_rule(
                fb_s,
                mode="two_consecutive_gated",
                threshold_px=g_cfg["tau"],
                gate_return_err_px=g_cfg["gate_return_err_px"],
                gate_frame_vc_max=g_cfg["gate_frame_vc_max"],
            )
            _, v_or = apply_fb_visibility_rule(fb_o, threshold_px=tau_t2, mode="two_consecutive")
            selected_traces[f"{tag}_{rank}"] = {
                "meta": rec,
                "gt_occ": c["gt_occ"][i].tolist(),
                "vis_base": fb_l.visibility_forward[0, :, i].numpy().tolist(),
                "vis_prob": np.round(fb_l.vis_prob_forward[0, :, i].numpy(), 4).tolist(),
                "conf_prob": np.round(fb_l.conf_prob_forward[0, :, i].numpy(), 4).tolist(),
                "fb_dist_last": [None if np.isnan(x) else round(float(x), 3) for x in fb_l.fb_distance_px[0, :, i].numpy()],
                "fb_dist_stable": [None if np.isnan(x) else round(float(x), 3) for x in fb_s.fb_distance_px[0, :, i].numpy()],
                "fb_dist_oracle": [None if np.isnan(x) else round(float(x), 3) for x in fb_o.fb_distance_px[0, :, i].numpy()],
                "vis_last_1f": v_l1[0, :, i].numpy().tolist(),
                "vis_last_2c": v_l2[0, :, i].numpy().tolist(),
                "vis_stable_gated": v_sg[0, :, i].numpy().tolist(),
                "vis_oracle_2c": v_or[0, :, i].numpy().tolist(),
            }

    # Simpan ringkasan lengkap JSON + CSV
    full_payload = {
        "env": env_info,
        "split": {"seed": args.seed, "val_videos": val_names, "test_videos": test_names},
        "locked_hparams": locked_hparams,
        "validation": {
            "baseline": val_base["summary"],
            "baseline_cost": val_base["cost"],
            "cheap_vis_thr_sweep": val_thr_vis_sweep,
            "cheap_vc_thr_sweep": val_thr_vc_sweep,
            "fb_threshold_sweep": val_fb_sweep,
            "gated_sweep_top15": sorted(gated_active, key=lambda x: (x["AJ"], x["OA"], x["occ_f1"]), reverse=True)[:15],
            "best_gated_selective": {
                "config": best_gated_sel,
                "summary": val_sel_res["summary"],
                "cost": val_sel_res["cost"],
            },
            "oracle_gated_val": best_oracle_gated_res["summary"],
            "anchor_audit_summary_tau5": audit_summary_tau5,
            "anchor_audit_summary_tau16": audit_summary_tau16,
        },
        "test": {
            "anchor_audit_summary": test_audit_summary,
            "methods": test_results,
            "case_candidates": {
                "top_success": top_success,
                "top_saved_drift": top_saved_drift,
                "top_failure_sg": top_failure_sg,
                "top_failure_l2": top_failure_l2,
            },
        },
    }

    with open(out_dir / "p13_full_results.json", "w", encoding="utf-8") as f:
        json.dump(full_payload, f, indent=2, ensure_ascii=False)
    with open(out_dir / "test_case_traces.json", "w", encoding="utf-8") as f:
        json.dump(selected_traces, f, indent=2, ensure_ascii=False)

    # Ekspor tabel ringkas CSV untuk data uji
    csv_rows = []
    for key, obj in test_results.items():
        s = obj["summary"]
        c = obj["cost"]
        b_aj = obj["bootstrap_vs_baseline"]["delta_AJ"]
        b_oa = obj["bootstrap_vs_baseline"]["delta_OA"]
        csv_rows.append({
            "method_key": key,
            "label": obj["label"],
            "AJ": s["AJ"],
            "dAJ_mean": b_aj["mean_diff"],
            "dAJ_ci95_low": b_aj["ci95_low"],
            "dAJ_ci95_high": b_aj["ci95_high"],
            "OA": s["OA"],
            "dOA_mean": b_oa["mean_diff"],
            "dOA_ci95_low": b_oa["ci95_low"],
            "dOA_ci95_high": b_oa["ci95_high"],
            "delta_vis_avg": s["delta_vis_avg"],
            "occ_precision": s["occ_precision"],
            "occ_recall": s["occ_recall"],
            "occ_f1": s["occ_f1"],
            "false_occ_rate": s["false_occ_rate"],
            "tracks_false_occ_pct": s["tracks_false_occ_pct"],
            "flip_total": s["flip_total"],
            "flip_correct": s["flip_correct"],
            "flip_false": s["flip_false"],
            "mean_total_sec": c["mean_total_sec_per_video"],
            "mean_extra_sec": c["mean_extra_sec_per_video"],
            "ms_per_frame": c["ms_per_frame"],
            "overhead_ratio": c["overhead_ratio"],
            "processed_tracks_pct": c["processed_tracks_pct"],
        })
    with open(out_dir / "test_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nSeluruh hasil tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()
