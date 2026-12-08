"""
Modul Perbaikan Status Keterlihatan CoTracker3 dengan Uji Balik (Paket P13).

Implementasi modular dan dapat diaktifkan/dinonaktifkan (toggleable) untuk
memperbaiki prediksi status keterlihatan (visibility) pada `cotracker3_offline`
menggunakan konsistensi maju-mundur (forward-backward check) tanpa mengubah
koordinat lintasan maju.

Spesifikasi (P13):
1. Jalankan CoTracker3 secara maju untuk memperoleh lintasan koordinat dan
   status keterlihatan awal; temukan bingkai terakhir saat tiap titik masih
   diprediksi terlihat beserta posisi prediksinya sebagai titik jangkar.
2. Balik urutan bingkai video dan lacak kembali tiap titik dari posisi jangkar
   tersebut; ukur jarak Euclidean (piksel) antara posisi maju dan mundur pada
   setiap bingkai yang bersesuaian.
3. Ubah status titik menjadi tidak terlihat jika jarak tersebut melewati ambang
   validasi:
   - mode="one_frame"       : pembanding sederhana (1 bingkai melewati ambang)
   - mode="two_consecutive" : metode usulan (2 bingkai berturut-turut)
   Koordinat akhir tetap memakai hasil pelacakan maju.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import torch


@dataclass
class ForwardBackwardOutput:
    """Keluaran lengkap inferensi maju dan (opsional) uji balik."""

    tracks_forward: torch.Tensor          # (1, T, N, 2) dalam piksel
    visibility_forward: torch.Tensor      # (1, T, N) bool
    tracks_backward: Optional[torch.Tensor] = None  # (1, T, N, 2) sejajar waktu maju
    fb_distance_px: Optional[torch.Tensor] = None   # (1, T, N) float jarak Euclidean (px)
    valid_mask: Optional[torch.Tensor] = None       # (1, T, N) bool rentang [t_q, t_anchor]
    anchor_frames: Optional[torch.Tensor] = None    # (N,) long indeks bingkai jangkar
    forward_time_sec: float = 0.0
    backward_time_sec: float = 0.0


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def run_cotracker3_forward_backward(
    model: torch.nn.Module,
    video: torch.Tensor,
    queries: torch.Tensor,
    enable_fb_check: bool = True,
    grid_size_support: int = 0,
) -> ForwardBackwardOutput:
    """
    Menjalankan `cotracker3_offline` secara maju, dan bila `enable_fb_check=True`,
    menjalankan pelacakan balik dari bingkai terakhir tiap titik terlihat.

    Args:
        model: Model `cotracker3_offline` yang sudah berada pada device target.
        video: Tensor video (1, T, 3, H, W), float32 rentang [0, 255].
        queries: Tensor query (1, N, 3) berisi (t_query, x, y) dalam piksel.
        enable_fb_check: Aktifkan/nonaktifkan komputasi lintasan balik (toggleable).
        grid_size_support: Ukuran grid titik pendukung tambahan (opsional, 0 = tanpa grid).

    Returns:
        ForwardBackwardOutput berisi lintasan maju, visibilitas maju, lintasan balik,
        jarak Euclidean per bingkai, dan catatan waktu inferensi.
    """
    device = video.device
    _, T, _, _, _ = video.shape
    N = queries.shape[1]

    # --- Tahap 1: Inferensi Maju ---
    _sync_cuda(device)
    t0 = time.perf_counter()
    pred_tracks_fwd, pred_vis_fwd = model(
        video,
        queries=queries,
        grid_size=grid_size_support,
        backward_tracking=True,
    )
    _sync_cuda(device)
    forward_time = time.perf_counter() - t0

    # Ambil hanya N titik query (mengabaikan titik support grid jika ada)
    tracks_fwd = pred_tracks_fwd[:, :, :N, :].float()
    vis_fwd = (pred_vis_fwd[:, :, :N] > 0.5).bool()

    if not enable_fb_check:
        return ForwardBackwardOutput(
            tracks_forward=tracks_fwd,
            visibility_forward=vis_fwd,
            forward_time_sec=forward_time,
        )

    # --- Cari bingkai terakhir ketika tiap titik masih diprediksi terlihat ---
    query_frames = queries[0, :, 0].long().clamp(0, T - 1)  # (N,)
    time_idx = torch.arange(T, device=device).unsqueeze(1).expand(T, N)  # (T, N)
    after_or_at_query = time_idx >= query_frames.unsqueeze(0)
    vis_valid_fwd = vis_fwd[0] & after_or_at_query  # (T, N)

    anchor_frames = torch.empty(N, dtype=torch.long, device=device)
    for i in range(N):
        visible_ts = torch.nonzero(vis_valid_fwd[:, i], as_tuple=False).squeeze(-1)
        if visible_ts.numel() > 0:
            anchor_frames[i] = visible_ts[-1]
        else:
            anchor_frames[i] = query_frames[i]

    point_indices = torch.arange(N, device=device)
    anchor_xy = tracks_fwd[0, anchor_frames, point_indices, :]  # (N, 2)

    # --- Tahap 2: Balik Urutan Bingkai & Pelacakan Mundur ---
    video_rev = torch.flip(video, dims=[1]).contiguous()
    rev_anchor_frames = (T - 1) - anchor_frames  # indeks jangkar pada video terbalik
    queries_rev = torch.cat(
        [rev_anchor_frames.float().unsqueeze(1), anchor_xy], dim=1
    ).unsqueeze(0)  # (1, N, 3)

    _sync_cuda(device)
    t1 = time.perf_counter()
    pred_tracks_rev, _ = model(
        video_rev,
        queries=queries_rev,
        grid_size=grid_size_support,
        backward_tracking=True,
    )
    _sync_cuda(device)
    backward_time = time.perf_counter() - t1

    # Balik kembali lintasan mundur agar sejajar dengan urutan waktu video asli
    tracks_bwd = torch.flip(pred_tracks_rev[:, :, :N, :].float(), dims=[1])

    # Jarak Euclidean dalam satuan piksel pada setiap bingkai
    fb_dist = torch.linalg.norm(tracks_fwd - tracks_bwd, dim=-1)  # (1, T, N)

    # Mask bingkai yang memiliki pasangan valid maju & balik: t_query <= t <= t_anchor
    valid_mask = (
        (time_idx >= query_frames.unsqueeze(0))
        & (time_idx <= anchor_frames.unsqueeze(0))
    ).unsqueeze(0)  # (1, T, N)

    return ForwardBackwardOutput(
        tracks_forward=tracks_fwd,
        visibility_forward=vis_fwd,
        tracks_backward=tracks_bwd,
        fb_distance_px=fb_dist,
        valid_mask=valid_mask,
        anchor_frames=anchor_frames,
        forward_time_sec=forward_time,
        backward_time_sec=backward_time,
    )


def apply_fb_visibility_rule(
    fb_output: ForwardBackwardOutput,
    threshold_px: float,
    mode: Literal["baseline", "one_frame", "two_consecutive"] = "two_consecutive",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Menerapkan aturan koreksi status keterlihatan berdasarkan jarak uji balik
    menggunakan lintasan balik yang sama untuk pembandingan adil.

    Koordinat lintasan TIDAK diubah (tetap memakai `fb_output.tracks_forward`).

    Args:
        fb_output: Hasil dari `run_cotracker3_forward_backward`.
        threshold_px: Ambang jarak Euclidean dalam satuan piksel.
        mode:
            - "baseline"        : kembalikan status keterlihatan asli CoTracker3.
            - "one_frame"       : ubah ke tidak terlihat jika dist > threshold pada 1 bingkai.
            - "two_consecutive" : ubah ke tidak terlihat hanya jika dist > threshold
                                  pada minimal 2 bingkai berturut-turut.

    Returns:
        Tuple (tracks_final, visibility_final):
            - tracks_final     : (1, T, N, 2) sama persis dengan tracks_forward
            - visibility_final : (1, T, N) bool setelah aturan diterapkan
    """
    tracks_final = fb_output.tracks_forward
    vis_fwd = fb_output.visibility_forward

    if mode == "baseline" or fb_output.fb_distance_px is None:
        return tracks_final, vis_fwd.clone()

    exceed = (fb_output.fb_distance_px > threshold_px) & fb_output.valid_mask  # (1, T, N)

    if mode == "one_frame":
        occlude_mask = exceed
    elif mode == "two_consecutive":
        # Tandai setiap bingkai yang termasuk dalam deretan >= 2 bingkai berturut-turut
        # yang melewati ambang (mode offline: cek pasangan (t-1, t) dan (t, t+1)).
        T = exceed.shape[1]
        if T < 2:
            occlude_mask = torch.zeros_like(exceed)
        else:
            pair_both = exceed[:, :-1, :] & exceed[:, 1:, :]  # (1, T-1, N)
            occlude_mask = torch.zeros_like(exceed)
            occlude_mask[:, :-1, :] |= pair_both
            occlude_mask[:, 1:, :] |= pair_both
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
