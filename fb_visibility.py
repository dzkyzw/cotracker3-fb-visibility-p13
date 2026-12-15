"""
Modul Perbaikan Status Keterlihatan CoTracker3 dengan Uji Balik (Paket P13).

Versi Tahap 3 (Revisi Tahap 2 + Reliabilitas Jangkar, Pembanding Murah,
Uji Balik Selektif, dan Diagnostik Oracle Anchor).

Seluruh varian mempertahankan koordinat lintasan maju (`tracks_forward`) tanpa
modifikasi bobot `cotracker3_offline`, serta bersifat modular dan toggleable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn.functional as F
from cotracker.models.core.model_utils import get_points_on_a_grid


AnchorStrategy = Literal["last_visible", "stable_segment", "oracle_gt_fwd", "oracle_gt_coords"]
RuleMode = Literal[
    "baseline",
    "threshold_vis",
    "threshold_vis_conf",
    "one_frame",
    "two_consecutive",
    "two_consecutive_gated",
]


@dataclass
class ForwardInferenceOutput:
    """Keluaran inferensi maju CoTracker3 beserta skor kontinu visibility & confidence."""

    tracks_forward: torch.Tensor          # (1, T, N, 2) dalam piksel (skala video input)
    vis_bool_forward: torch.Tensor        # (1, T, N) bool baseline resmi (vis_prob > 0.9)
    vis_prob_forward: torch.Tensor        # (1, T, N) float [0, 1] sigmoid visibility
    conf_prob_forward: torch.Tensor       # (1, T, N) float [0, 1] sigmoid confidence
    query_frames: torch.Tensor            # (N,) long indeks bingkai kueri
    forward_time_sec: float = 0.0


@dataclass
class AnchorSelectionResult:
    """Hasil pemilihan titik jangkar per track beserta fitur kestabilan lokalnya."""

    anchor_frames: torch.Tensor           # (N,) long indeks bingkai jangkar
    anchor_coords: torch.Tensor           # (N, 2) float koordinat jangkar (piksel)
    has_valid_anchor: torch.Tensor        # (N,) bool apakah jangkar memenuhi syarat
    anchor_vis_prob: torch.Tensor         # (N,) float vis_prob pada bingkai jangkar
    anchor_conf_prob: torch.Tensor        # (N,) float conf_prob pada bingkai jangkar
    anchor_vc_prob: torch.Tensor          # (N,) float vis*conf pada bingkai jangkar
    stable_seg_len: torch.Tensor          # (N,) long panjang segmen stabil sebelum/hingga jangkar
    anchor_local_speed: torch.Tensor      # (N,) float gerak lokal rata-rata di sekitar jangkar (px/frame)
    strategy: str = "last_visible"


@dataclass
class ForwardBackwardOutput:
    """Keluaran lengkap inferensi maju dan (opsional) uji balik dari suatu strategi jangkar."""

    tracks_forward: torch.Tensor          # (1, T, N, 2) dalam piksel
    visibility_forward: torch.Tensor      # (1, T, N) bool baseline resmi
    vis_prob_forward: Optional[torch.Tensor] = None    # (1, T, N) float [0, 1]
    conf_prob_forward: Optional[torch.Tensor] = None   # (1, T, N) float [0, 1]
    query_frames: Optional[torch.Tensor] = None        # (N,) long
    tracks_backward: Optional[torch.Tensor] = None     # (1, T, N, 2) sejajar waktu maju
    fb_distance_px: Optional[torch.Tensor] = None      # (1, T, N) float jarak Euclidean (px)
    valid_mask: Optional[torch.Tensor] = None          # (1, T, N) bool rentang [t_q, t_anchor]
    anchor_frames: Optional[torch.Tensor] = None       # (N,) long indeks bingkai jangkar
    has_valid_anchor: Optional[torch.Tensor] = None    # (N,) bool apakah jangkar valid
    processed_track_mask: Optional[torch.Tensor] = None  # (N,) bool track yang benar-benar dilacak balik
    anchor_return_err_px: Optional[torch.Tensor] = None  # (N,) float d_{t_q} (galat pulang ke kueri)
    anchor_vis_prob: Optional[torch.Tensor] = None     # (N,) float
    anchor_conf_prob: Optional[torch.Tensor] = None    # (N,) float
    stable_seg_len: Optional[torch.Tensor] = None      # (N,) long
    anchor_local_speed: Optional[torch.Tensor] = None  # (N,) float
    forward_time_sec: float = 0.0
    backward_time_sec: float = 0.0


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def run_cotracker3_predictor_with_scores(
    predictor: torch.nn.Module,
    video: torch.Tensor,
    queries: torch.Tensor,
    grid_size_support: int = 0,
    backward_tracking: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Menjalankan `CoTrackerPredictor` (cotracker3_offline) dengan alur identik
    `_compute_sparse_tracks`, sekaligus mengembalikan skor kontinu `vis_prob`
    dan `conf_prob` dari `CoTrackerThreeOffline.forward` tanpa mengubah bobot.

    Returns:
        tracks: (B, T, N, 2) koordinat pada skala piksel input (H, W)
        vis_bool: (B, T, N) bool identik dengan keluaran resmi predictor (vis_prob > 0.9)
        vis_prob: (B, T, N) float [0, 1] probabilitas visibility kontinu
        conf_prob: (B, T, N) float [0, 1] probabilitas confidence kontinu
    """
    B, T, C, H, W = video.shape
    N = queries.shape[1]
    interp_shape = predictor.interp_shape

    video_resized = video.reshape(B * T, C, H, W)
    video_resized = F.interpolate(
        video_resized, tuple(interp_shape), mode="bilinear", align_corners=True
    )
    video_resized = video_resized.reshape(B, T, 3, interp_shape[0], interp_shape[1])

    q_scaled = queries.clone()
    q_scaled[:, :, 1:] *= q_scaled.new_tensor(
        [
            (interp_shape[1] - 1) / (W - 1),
            (interp_shape[0] - 1) / (H - 1),
        ]
    )

    add_support_grid = grid_size_support == 0
    if add_support_grid:
        grid_pts = get_points_on_a_grid(
            predictor.support_grid_size, interp_shape, device=video.device
        )
        grid_pts = torch.cat([torch.zeros_like(grid_pts[:, :, :1]), grid_pts], dim=2)
        grid_pts = grid_pts.repeat(B, 1, 1)
        q_all = torch.cat([q_scaled, grid_pts], dim=1)
    else:
        q_all = q_scaled

    tracks, vis_prob, conf_prob, _ = predictor.model.forward(
        video=video_resized, queries=q_all, iters=6
    )

    if backward_tracking:
        inv_video = video_resized.flip(1).clone()
        inv_queries = q_all.clone()
        inv_queries[:, :, 0] = inv_video.shape[1] - inv_queries[:, :, 0] - 1

        inv_tracks, inv_vis, inv_conf, _ = predictor.model(
            video=inv_video, queries=inv_queries, iters=6
        )
        inv_tracks = inv_tracks.flip(1)
        inv_vis = inv_vis.flip(1)
        inv_conf = inv_conf.flip(1)

        arange = torch.arange(T, device=q_all.device)[None, :, None]
        mask_2d = arange < q_all[:, None, :, 0]
        mask_xy = mask_2d.unsqueeze(-1).repeat(1, 1, 1, 2)

        tracks[mask_xy] = inv_tracks[mask_xy]
        vis_prob[mask_2d] = inv_vis[mask_2d]
        conf_prob[mask_2d] = inv_conf[mask_2d]

    if add_support_grid:
        sg = predictor.support_grid_size ** 2
        tracks = tracks[:, :, :-sg]
        vis_prob = vis_prob[:, :, :-sg]
        conf_prob = conf_prob[:, :, :-sg]

    # Ambang bawaan resmi CoTrackerPredictor (predictor.py baris 170)
    vis_bool = vis_prob > 0.9

    for i in range(B):
        queries_t = q_scaled[i, :N, 0].to(torch.int64)
        arange_n = torch.arange(0, N, device=video.device)
        tracks[i, queries_t, arange_n] = q_scaled[i, :N, 1:]
        vis_bool[i, queries_t, arange_n] = True

    tracks = tracks * tracks.new_tensor(
        [(W - 1) / (interp_shape[1] - 1), (H - 1) / (interp_shape[0] - 1)]
    )

    return (
        tracks[:, :, :N, :].float(),
        vis_bool[:, :, :N].bool(),
        vis_prob[:, :, :N].float(),
        conf_prob[:, :, :N].float(),
    )


@torch.no_grad()
def run_cotracker3_forward_only(
    model: torch.nn.Module,
    video: torch.Tensor,
    queries: torch.Tensor,
    grid_size_support: int = 0,
    backward_tracking: bool = True,
) -> ForwardInferenceOutput:
    """Menjalankan inferensi maju CoTracker3 sekali dan mencatat durasinya."""
    device = video.device
    _, T, _, _, _ = video.shape
    query_frames = queries[0, :, 0].long().clamp(0, T - 1)

    _sync_cuda(device)
    t0 = time.perf_counter()
    tracks_fwd, vis_bool, vis_prob, conf_prob = run_cotracker3_predictor_with_scores(
        predictor=model,
        video=video,
        queries=queries,
        grid_size_support=grid_size_support,
        backward_tracking=backward_tracking,
    )
    _sync_cuda(device)
    fwd_time = time.perf_counter() - t0

    return ForwardInferenceOutput(
        tracks_forward=tracks_fwd,
        vis_bool_forward=vis_bool,
        vis_prob_forward=vis_prob,
        conf_prob_forward=conf_prob,
        query_frames=query_frames,
        forward_time_sec=fwd_time,
    )


def compute_local_motion_speed(tracks_fwd: torch.Tensor) -> torch.Tensor:
    """Menghitung perpindahan piksel antar-bingkai ||P_t - P_{t-1}||_2 berbentuk (T, N)."""
    pts = tracks_fwd[0]  # (T, N, 2)
    T, N, _ = pts.shape
    speed = torch.zeros((T, N), dtype=pts.dtype, device=pts.device)
    if T > 1:
        speed[1:] = torch.linalg.norm(pts[1:] - pts[:-1], dim=-1)
    return speed


def select_anchors(
    fwd_out: ForwardInferenceOutput,
    strategy: AnchorStrategy = "last_visible",
    min_seg_len: int = 5,
    min_vis_prob: float = 0.95,
    min_conf_prob: float = 0.80,
    max_speed_px: float = 15.0,
    gt_occluded: Optional[torch.Tensor] = None,
    gt_tracks: Optional[torch.Tensor] = None,
) -> AnchorSelectionResult:
    """
    Memilih titik jangkar per track berdasarkan strategi:
    - "last_visible"     : bingkai terakhir t >= t_q yang diprediksi terlihat (Tahap 2).
    - "stable_segment"   : bingkai terakhir t >= t_q yang mengakhiri segmen stabil
                           minimal `min_seg_len` bingkai berturut-turut dengan
                           vis_prob >= min_vis_prob, conf_prob >= min_conf_prob,
                           dan gerak lokal <= max_speed_px.
    - "oracle_gt_fwd"    : diagnostik batas atas — bingkai terakhir t >= t_q yang
                           benar-benar terlihat menurut GT, memakai koordinat maju.
    - "oracle_gt_coords" : diagnostik batas atas — bingkai terakhir t >= t_q yang
                           benar-benar terlihat menurut GT, memakai koordinat GT.
    """
    tracks = fwd_out.tracks_forward[0]     # (T, N, 2)
    vis_bool = fwd_out.vis_bool_forward[0]  # (T, N)
    vis_prob = fwd_out.vis_prob_forward[0]  # (T, N)
    conf_prob = fwd_out.conf_prob_forward[0]  # (T, N)
    q_frames = fwd_out.query_frames         # (N,)
    T, N, _ = tracks.shape
    device = tracks.device

    speed = compute_local_motion_speed(fwd_out.tracks_forward)  # (T, N)

    # Mask kestabilan per bingkai (dipakai juga untuk menghitung panjang segmen stabil)
    stable_frame_mask = (
        vis_bool
        & (vis_prob >= min_vis_prob)
        & (conf_prob >= min_conf_prob)
        & (speed <= max_speed_px)
    )

    # Hitung panjang segmen stabil berturut-turut yang berakhir di tiap bingkai t
    run_len = torch.zeros((T, N), dtype=torch.long, device=device)
    for t in range(T):
        if t == 0:
            run_len[t] = stable_frame_mask[t].long()
        else:
            run_len[t] = torch.where(
                stable_frame_mask[t],
                run_len[t - 1] + 1,
                torch.zeros_like(run_len[t - 1]),
            )

    anchor_frames = torch.empty(N, dtype=torch.long, device=device)
    anchor_coords = torch.empty((N, 2), dtype=tracks.dtype, device=device)
    has_valid = torch.zeros(N, dtype=torch.bool, device=device)
    seg_lens = torch.zeros(N, dtype=torch.long, device=device)
    local_speeds = torch.zeros(N, dtype=tracks.dtype, device=device)

    for i in range(N):
        tq = int(q_frames[i].item())
        if strategy == "last_visible":
            vis_ts = torch.nonzero(vis_bool[tq:, i], as_tuple=False).squeeze(-1)
            if vis_ts.numel() > 0:
                ta = tq + int(vis_ts[-1].item())
                anchor_frames[i] = ta
                anchor_coords[i] = tracks[ta, i]
                has_valid[i] = ta > tq
            else:
                anchor_frames[i] = tq
                anchor_coords[i] = tracks[tq, i]
                has_valid[i] = False

        elif strategy == "stable_segment":
            # Cari bingkai terakhir t > tq dengan panjang segmen stabil >= min_seg_len
            # (atau jika segmen mulai di tq, panjang efektif dihitung sejak tq).
            cand = []
            cur_run = 0
            for t in range(tq, T):
                is_ok = bool(stable_frame_mask[t, i].item()) or (t == tq)
                if is_ok:
                    cur_run += 1
                else:
                    cur_run = 0
                if t > tq and cur_run >= min_seg_len:
                    cand.append((t, cur_run))
            if len(cand) > 0:
                ta, clen = cand[-1]
                anchor_frames[i] = ta
                anchor_coords[i] = tracks[ta, i]
                has_valid[i] = True
                seg_lens[i] = clen
            else:
                anchor_frames[i] = tq
                anchor_coords[i] = tracks[tq, i]
                has_valid[i] = False
                seg_lens[i] = 0

        elif strategy in ("oracle_gt_fwd", "oracle_gt_coords"):
            if gt_occluded is None:
                raise ValueError("Strategi oracle memerlukan `gt_occluded`.")
            gt_vis_i = (~gt_occluded[i, tq:])
            vis_ts = torch.nonzero(gt_vis_i, as_tuple=False).squeeze(-1)
            if vis_ts.numel() > 0:
                ta = tq + int(vis_ts[-1].item())
                anchor_frames[i] = ta
                if strategy == "oracle_gt_coords" and gt_tracks is not None:
                    anchor_coords[i] = gt_tracks[i, ta]
                else:
                    anchor_coords[i] = tracks[ta, i]
                has_valid[i] = ta > tq
            else:
                anchor_frames[i] = tq
                anchor_coords[i] = tracks[tq, i]
                has_valid[i] = False
        else:
            raise ValueError(f"Strategi jangkar tidak dikenal: {strategy}")

        ta_val = int(anchor_frames[i].item())
        if strategy != "stable_segment":
            seg_lens[i] = run_len[ta_val, i]
        # Rata-rata gerak lokal pada jendela 3 bingkai di sekitar jangkar
        lo = max(tq + 1, ta_val - 2)
        hi = min(T, ta_val + 1)
        if hi > lo:
            local_speeds[i] = speed[lo:hi, i].mean()
        else:
            local_speeds[i] = 0.0

    idx_n = torch.arange(N, device=device)
    a_vis = vis_prob[anchor_frames, idx_n]
    a_conf = conf_prob[anchor_frames, idx_n]
    a_vc = a_vis * a_conf

    return AnchorSelectionResult(
        anchor_frames=anchor_frames,
        anchor_coords=anchor_coords,
        has_valid_anchor=has_valid,
        anchor_vis_prob=a_vis,
        anchor_conf_prob=a_conf,
        anchor_vc_prob=a_vc,
        stable_seg_len=seg_lens,
        anchor_local_speed=local_speeds,
        strategy=strategy,
    )


@torch.no_grad()
def run_backward_from_anchors(
    model: torch.nn.Module,
    video: torch.Tensor,
    fwd_out: ForwardInferenceOutput,
    anchor_res: AnchorSelectionResult,
    active_track_mask: Optional[torch.Tensor] = None,
    grid_size_support: int = 0,
    backward_tracking_in_rev: bool = True,
) -> ForwardBackwardOutput:
    """
    Menjalankan pelacakan mundur dari titik jangkar terpilih.
    Jika `active_track_mask` diberikan (True = track perlu diuji balik), hanya
    subset track tersebut yang dikirim ke model sehingga menghemat komputasi.
    """
    device = video.device
    _, T, _, _, _ = video.shape
    N = fwd_out.tracks_forward.shape[2]
    q_frames = fwd_out.query_frames

    if active_track_mask is None:
        proc_mask = anchor_res.has_valid_anchor.clone()
    else:
        proc_mask = active_track_mask.to(device).bool() & anchor_res.has_valid_anchor

    tracks_bwd = torch.full_like(fwd_out.tracks_forward, float("nan"))
    fb_dist = torch.full((1, T, N), float("nan"), device=device)
    valid_mask = torch.zeros((1, T, N), dtype=torch.bool, device=device)
    return_err = torch.full((N,), float("nan"), device=device)

    selected_idx = torch.nonzero(proc_mask, as_tuple=False).squeeze(-1)
    backward_time = 0.0

    if selected_idx.numel() > 0:
        video_rev = torch.flip(video, dims=[1]).contiguous()
        rev_anchor_frames = (T - 1) - anchor_res.anchor_frames[selected_idx]
        anchor_xy = anchor_res.anchor_coords[selected_idx]
        queries_rev = torch.cat(
            [rev_anchor_frames.float().unsqueeze(1), anchor_xy], dim=1
        ).unsqueeze(0)  # (1, K, 3)

        _sync_cuda(device)
        t1 = time.perf_counter()
        pred_tracks_rev, _ = model(
            video_rev,
            queries=queries_rev,
            grid_size=grid_size_support,
            backward_tracking=backward_tracking_in_rev,
        )
        _sync_cuda(device)
        backward_time = time.perf_counter() - t1

        unflipped = torch.flip(
            pred_tracks_rev[:, :, : selected_idx.numel(), :].float(), dims=[1]
        )  # (1, T, K, 2)
        tracks_bwd[:, :, selected_idx, :] = unflipped

        dist_sub = torch.linalg.norm(
            fwd_out.tracks_forward[:, :, selected_idx, :] - unflipped, dim=-1
        )  # (1, T, K)
        fb_dist[:, :, selected_idx] = dist_sub

        time_idx = torch.arange(T, device=device).unsqueeze(1)  # (T, 1)
        q_sub = q_frames[selected_idx].unsqueeze(0)             # (1, K)
        a_sub = anchor_res.anchor_frames[selected_idx].unsqueeze(0)
        valid_sub = (time_idx >= q_sub) & (time_idx <= a_sub)   # (T, K)
        valid_mask[0, :, selected_idx] = valid_sub

        # Hitung galat pulang ke bingkai kueri d_{t_q} (self-check tanpa GT)
        for k_pos, orig_i in enumerate(selected_idx.tolist()):
            tq = int(q_frames[orig_i].item())
            return_err[orig_i] = dist_sub[0, tq, k_pos]

    return ForwardBackwardOutput(
        tracks_forward=fwd_out.tracks_forward,
        visibility_forward=fwd_out.vis_bool_forward,
        vis_prob_forward=fwd_out.vis_prob_forward,
        conf_prob_forward=fwd_out.conf_prob_forward,
        query_frames=q_frames,
        tracks_backward=tracks_bwd,
        fb_distance_px=fb_dist,
        valid_mask=valid_mask,
        anchor_frames=anchor_res.anchor_frames,
        has_valid_anchor=anchor_res.has_valid_anchor,
        processed_track_mask=proc_mask,
        anchor_return_err_px=return_err,
        anchor_vis_prob=anchor_res.anchor_vis_prob,
        anchor_conf_prob=anchor_res.anchor_conf_prob,
        stable_seg_len=anchor_res.stable_seg_len,
        anchor_local_speed=anchor_res.anchor_local_speed,
        forward_time_sec=fwd_out.forward_time_sec,
        backward_time_sec=backward_time,
    )


@torch.no_grad()
def run_cotracker3_forward_backward(
    model: torch.nn.Module,
    video: torch.Tensor,
    queries: torch.Tensor,
    enable_fb_check: bool = True,
    grid_size_support: int = 0,
    anchor_strategy: AnchorStrategy = "last_visible",
    min_seg_len: int = 5,
    min_vis_prob: float = 0.95,
    min_conf_prob: float = 0.80,
    max_speed_px: float = 15.0,
) -> ForwardBackwardOutput:
    """
    Wrapper kompatibel Tahap 2 + Tahap 3 untuk menjalankan maju + (opsional) uji balik.
    """
    fwd_out = run_cotracker3_forward_only(
        model=model,
        video=video,
        queries=queries,
        grid_size_support=grid_size_support,
        backward_tracking=True,
    )
    if not enable_fb_check:
        return ForwardBackwardOutput(
            tracks_forward=fwd_out.tracks_forward,
            visibility_forward=fwd_out.vis_bool_forward,
            vis_prob_forward=fwd_out.vis_prob_forward,
            conf_prob_forward=fwd_out.conf_prob_forward,
            query_frames=fwd_out.query_frames,
            forward_time_sec=fwd_out.forward_time_sec,
        )

    anchor_res = select_anchors(
        fwd_out=fwd_out,
        strategy=anchor_strategy,
        min_seg_len=min_seg_len,
        min_vis_prob=min_vis_prob,
        min_conf_prob=min_conf_prob,
        max_speed_px=max_speed_px,
    )
    return run_backward_from_anchors(
        model=model,
        video=video,
        fwd_out=fwd_out,
        anchor_res=anchor_res,
        grid_size_support=grid_size_support,
    )


def select_uncertain_tracks(
    fwd_out: ForwardInferenceOutput,
    conf_uncert_thr: float = 0.85,
    vis_uncert_thr: float = 0.97,
    mode: Literal["conf", "vis", "vis_conf"] = "vis_conf",
) -> torch.Tensor:
    """
    Memilih subset track yang memiliki setidaknya satu bingkai prediksi visible
    (t > t_q) dengan skor keyakinan di bawah ambang keraguan untuk uji balik selektif.
    """
    vis_bool = fwd_out.vis_bool_forward[0]    # (T, N)
    vis_prob = fwd_out.vis_prob_forward[0]    # (T, N)
    conf_prob = fwd_out.conf_prob_forward[0]  # (T, N)
    q_frames = fwd_out.query_frames           # (N,)
    T, N = vis_bool.shape
    device = vis_bool.device

    selected = torch.zeros(N, dtype=torch.bool, device=device)
    for i in range(N):
        tq = int(q_frames[i].item())
        if tq + 1 >= T:
            continue
        vb = vis_bool[tq + 1 :, i]
        if not vb.any():
            continue
        if mode == "conf":
            score = conf_prob[tq + 1 :, i][vb]
            selected[i] = bool((score < conf_uncert_thr).any().item())
        elif mode == "vis":
            score = vis_prob[tq + 1 :, i][vb]
            selected[i] = bool((score < vis_uncert_thr).any().item())
        elif mode == "vis_conf":
            score = (vis_prob[tq + 1 :, i] * conf_prob[tq + 1 :, i])[vb]
            selected[i] = bool((score < conf_uncert_thr).any().item())
        else:
            raise ValueError(f"Mode seleksi tidak dikenal: {mode}")
    return selected


def apply_fb_visibility_rule(
    fb_output: ForwardBackwardOutput,
    threshold_px: float = 16.0,
    mode: RuleMode = "two_consecutive",
    vis_threshold: float = 0.9,
    gate_return_err_px: Optional[float] = None,
    gate_frame_vc_max: Optional[float] = None,
    gate_frame_conf_max: Optional[float] = None,
    gate_anchor_conf_min: Optional[float] = None,
    min_consecutive: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Menerapkan aturan koreksi status keterlihatan tanpa mengubah `tracks_forward`.

    Mode yang didukung:
    - "baseline"              : status asli CoTracker3 (vis_prob > 0.9).
    - "threshold_vis"         : pembanding murah — kalibrasi ambang vis_prob > vis_threshold.
    - "threshold_vis_conf"    : pembanding murah — kalibrasi ambang (vis_prob * conf_prob) > vis_threshold.
    - "one_frame"             : ubah visible -> occluded jika d_t > threshold_px pada 1 bingkai.
    - "two_consecutive"       : ubah jika d_t > threshold_px pada >= 2 bingkai berturut-turut.
    - "two_consecutive_gated" : jangkar stabil + opsi mempertahankan status semula (abstention)
                                bila kualitas jangkar atau bukti oklusi lokal lemah.
    """
    tracks_final = fb_output.tracks_forward
    vis_fwd = fb_output.visibility_forward
    q_frames = fb_output.query_frames

    if mode == "baseline":
        return tracks_final, vis_fwd.clone()

    if mode == "threshold_vis":
        assert fb_output.vis_prob_forward is not None
        vis_new = (fb_output.vis_prob_forward > vis_threshold).bool()
        if q_frames is not None:
            for i in range(q_frames.numel()):
                vis_new[0, int(q_frames[i].item()), i] = True
        return tracks_final, vis_new

    if mode == "threshold_vis_conf":
        assert fb_output.vis_prob_forward is not None and fb_output.conf_prob_forward is not None
        vis_new = ((fb_output.vis_prob_forward * fb_output.conf_prob_forward) > vis_threshold).bool()
        if q_frames is not None:
            for i in range(q_frames.numel()):
                vis_new[0, int(q_frames[i].item()), i] = True
        return tracks_final, vis_new

    if fb_output.fb_distance_px is None or fb_output.valid_mask is None:
        return tracks_final, vis_fwd.clone()

    # Hanya evaluasi bingkai valid dan strictly setelah query frame (t > t_q)
    T, N = vis_fwd.shape[1], vis_fwd.shape[2]
    after_q = torch.ones((1, T, N), dtype=torch.bool, device=vis_fwd.device)
    if q_frames is not None:
        t_grid = torch.arange(T, device=vis_fwd.device).view(1, T, 1)
        after_q = t_grid > q_frames.view(1, 1, N)

    valid = fb_output.valid_mask & after_q & (~torch.isnan(fb_output.fb_distance_px))
    exceed = (fb_output.fb_distance_px > threshold_px) & valid

    if mode == "one_frame":
        occlude_mask = exceed
    elif mode in ("two_consecutive", "two_consecutive_gated"):
        k = max(2, int(min_consecutive))
        occlude_mask = torch.zeros_like(exceed)
        if T >= k:
            # Tandai semua bingkai yang termasuk dalam deretan >= k bingkai berturut-turut
            win = exceed[:, : T - k + 1, :].clone()
            for offset in range(1, k):
                win &= exceed[:, offset : T - k + 1 + offset, :]
            for offset in range(k):
                occlude_mask[:, offset : T - k + 1 + offset, :] |= win

        if mode == "two_consecutive_gated":
            # 1. Track-level gating: pertahankan status semula jika jangkar tidak reliabel
            track_ok = torch.ones(N, dtype=torch.bool, device=vis_fwd.device)
            if fb_output.has_valid_anchor is not None:
                track_ok &= fb_output.has_valid_anchor
            if gate_return_err_px is not None and fb_output.anchor_return_err_px is not None:
                ret_err = fb_output.anchor_return_err_px
                track_ok &= (~torch.isnan(ret_err)) & (ret_err <= gate_return_err_px)
            if gate_anchor_conf_min is not None and fb_output.anchor_conf_prob is not None:
                track_ok &= fb_output.anchor_conf_prob >= gate_anchor_conf_min

            occlude_mask &= track_ok.view(1, 1, N)

            # 2. Frame-level gating: hanya ubah jika bukti confidence/visibilitas lokal mendukung
            if gate_frame_vc_max is not None and fb_output.vis_prob_forward is not None and fb_output.conf_prob_forward is not None:
                vc = fb_output.vis_prob_forward * fb_output.conf_prob_forward
                occlude_mask &= vc < gate_frame_vc_max
            if gate_frame_conf_max is not None and fb_output.conf_prob_forward is not None:
                occlude_mask &= fb_output.conf_prob_forward < gate_frame_conf_max
    else:
        raise ValueError(f"Mode tidak dikenal: {mode}")

    vis_final = vis_fwd & (~occlude_mask)
    return tracks_final, vis_final


def summarize_fb_flip_stats(
    vis_baseline: torch.Tensor,
    vis_corrected: torch.Tensor,
) -> Dict[str, int]:
    """Menghitung jumlah prediksi yang diubah dari terlihat -> tidak terlihat."""
    flipped = (vis_baseline & (~vis_corrected)).sum().item()
    total_visible_base = vis_baseline.sum().item()
    return {
        "flipped_vis_to_occ": int(flipped),
        "baseline_visible_count": int(total_visible_base),
    }
