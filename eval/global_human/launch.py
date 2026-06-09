import os
import sys
import gc

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
import numpy as np
import torch
import argparse

from copy import deepcopy
from eval.global_human.metadata import dataset_metadata
from eval.global_human.utils import *

from accelerate import PartialState
from add_ckpt_path import add_path_to_dust3r

from collections import defaultdict, Counter
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

def get_args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--weights",
        type=str,
        help="path to the model weights",
        default="",
    )
    parser.add_argument("--device", type=str, default="cuda", help="pytorch device")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="value for outdir",
    )
    parser.add_argument(
        "--no_crop", type=bool, default=True, help="whether to crop input data"
    )
    parser.add_argument(
        "--eval_dataset",
        type=str,
        default="bedlam",
        choices=list(dataset_metadata.keys()),
    )

    parser.add_argument("--crop_res", type=int, nargs=2, metavar=("W", "H"), default=None)
    parser.add_argument("--size", type=int, default="224")
    parser.add_argument("--shuffle", action="store_true", default=False)
    parser.add_argument("--revisit", type=int, default=1)
    parser.add_argument("--freeze_state", action="store_true", default=False)
    parser.add_argument("--solve_pose", action="store_true", default=False)
    parser.add_argument("--vis", action="store_true", default=False)
    parser.add_argument("--save", action="store_true", default=False)
    parser.add_argument(
        "--save_replay", action="store_true", default=False,
        help="Per sample, write a gzip-compressed replay.pkl.gz bundle "
             "(pts3ds/colors/conf/msks/verts/cam_dict/smpl_*) matching demo.py "
             "--save_scene so replay.py can open the eval'd sequence in "
             "SceneHumanViewer. replay.py transparently handles .pkl.gz.",
    )
    parser.add_argument("--is_naive", action="store_true", default=False)
    parser.add_argument("--use_ttt3r", action="store_true", default=False)
    parser.add_argument("--reset_interval", type=int, default=100000000)
    parser.add_argument("--use_fake_K", action="store_true", default=False)
    parser.add_argument(
        "--chunk_size", type=int, default=32,
        help="Frames per inference chunk; bounds peak inference RAM.",
    )
    parser.add_argument(
        "--num_workers", type=int, default=0,
        help="DataLoader workers for input frame decoding. 0 keeps everything in main process.",
    )
    parser.add_argument(
        "--max_frames", type=int, default=None,
        help="If set, truncate each sequence's filelist to this many frames "
             "(verification convenience; leave unset for normal runs).",
    )
    parser.add_argument(
        "--seq_list_file", type=str, default=None,
        help="Path to a txt file with tagged sequences (one per line, e.g. "
             "'emdb:P2/19_indoor_walk_off_mvs' or 'video:GoodMornin1'). "
             "Required when --eval_dataset is 'custom'.",
    )
    parser.add_argument(
        "--skip_existing", action="store_true", default=False,
        help="Skip any sequence whose <tag>__<seq>/summary.txt already exists "
             "in --output_dir, before running inference. Lets a re-submitted "
             "run resume a partially-completed eval (e.g. after an OOM).",
    )
    parser.add_argument(
        "--optimize", action=argparse.BooleanOptionalAction, default=False,
        help="Run joint post-optimization on SMPL-X parameters before metric "
             "computation. Both human-human and self-penetration terms run "
             "in a single Adam loop; set --opt_hh_weight 0 or "
             "--opt_selfpen_weight 0 to disable either term independently. "
             "Single-person datasets (EMDB) get a free hh=0 since there are "
             "no pairs; multi-person datasets (3DPW) use both by default.",
    )
    parser.add_argument(
        "--eval_hh_sdf", action=argparse.BooleanOptionalAction, default=True,
        help="Compute the VolumetricSMPL-SDF-based human-human intersection "
             "metric (hh_sdf_total_depth_mm, hh_sdf_intersection_ratio) "
             "alongside the BVH polygon-mesh version. On by default since "
             "the volume is attached for the optimizer anyway; pass "
             "--no-eval_hh_sdf to skip when no GPU memory headroom.",
    )
    parser.add_argument("--opt_max_iters", type=int, default=100)
    parser.add_argument("--opt_lr", type=float, default=5e-3)
    parser.add_argument("--opt_hh_weight", type=float, default=3e3,
                        help="Weight on human-human penetration. 0 disables.")
    parser.add_argument("--opt_selfpen_weight", type=float, default=1e3,
                        help="Weight on per-body self-penetration. 0 disables.")
    parser.add_argument("--opt_pose_prior_weight", type=float, default=1e2,
                        help="Weight on the 6D rotation prior keeping poses "
                             "near Human3R's prediction.")
    parser.add_argument("--opt_transl_prior_weight", type=float, default=1.0,
                        help="Weight on the L2 transl drift from Human3R's "
                             "prediction.")
    parser.add_argument("--opt_converge_below", type=float, default=1e-6,
                        help="Stop a frame's Adam loop once (hh + selfpen) "
                             "drops below this.")
    parser.add_argument(
        "--vsmpl_device", type=str, default=None,
        help="Device for VolumetricSMPL metric / post-optimization. Defaults to --device.",
    )
    return parser

def get_seq_list(metadata, img_path):
    get_seq_func = metadata.get("get_seq_func", None)
    split = metadata.get("split", "")
    
    if get_seq_func:
        annots = metadata["get_annot_func"](img_path, split)
        seq_list, seq_to_images = get_seq_func(img_path, split, annots)
        return seq_list, seq_to_images, annots
    
    if metadata.get("full_seq", False):
        seq_dir = f"{img_path}/{split}"
        seq_list = [seq for seq in os.listdir(seq_dir) 
                   if os.path.isdir(os.path.join(seq_dir, seq))]
        return sorted(seq_list), None, None
    else:
        return  sorted(metadata.get("seq_list", [])), None, None

def get_file_list(metadata, img_path, seq, seq_to_images=None):
    dir_path = metadata["dir_path_func"](img_path, seq)
    subsample = metadata.get("subsample", 1)
    max_frames = metadata.get("max_frames", None)

    if seq_to_images is not None:
        filelist = [os.path.join(dir_path, name) for name in seq_to_images[seq]]
    else:
        filelist = [os.path.join(dir_path, name) for name in os.listdir(dir_path)]

    filelist.sort()
    
    if max_frames is not None:
        filelist = filelist[:max_frames]

    sampled_indices = list(range(0, len(filelist), subsample))
    filelist = filelist[::subsample]
    return filelist, sampled_indices

def get_pred_smpl(pred, gt, f_id, is_naive, smpl_layer, mhmr_img_res, K_to_proj):
    n_humans_i = pred['shape'][f_id].shape[0]
    expand = lambda x: x.expand(n_humans_i, -1, -1)

    with torch.no_grad():
        if is_naive:
            dist = pred['transl'][f_id][:, 0].unsqueeze(-1)
            dist = to_euclidean_dist(
                mhmr_img_res, dist, expand(gt['K_mhmr'][f_id]))
            smpl_out = smpl_layer(
                pred['rotvec'][f_id], 
                pred['shape'][f_id], 
                None, 
                pred['loc'][f_id], 
                dist, 
                K=expand(gt['K_mhmr'][f_id]), 
                expression=pred['expression'][f_id],
                K_to_proj=expand(gt['K'][f_id]),
                )
            pred['transl'][f_id] = smpl_out['smpl_transl']
        else:
            smpl_out = smpl_layer(
                pred['rotvec'][f_id], 
                pred['shape'][f_id], 
                pred['transl'][f_id], 
                None, None, 
                K=expand(K_to_proj[f_id]), 
                expression=pred['expression'][f_id])
    
    return smpl_out['smpl_v3d']

def match_2d(pr_j2d, gt_j2d):
    # match pred to gt - based on 2d bbox
    gt_j2d = gt_j2d.numpy()
    bestMatch, falsePositives, misses = match_2d_greedy(
        pr_j2d.numpy()[:,:gt_j2d.shape[1]],
        gt_j2d,
        np.ones_like(gt_j2d[...,0]).astype(np.bool_))

    update = {
        'count': len(gt_j2d),
        'miss': len(misses),
        'fp': len(falsePositives)
    }

    return bestMatch, update


_CSV_PER_HUMAN_COLS = [
    "me_mpjpe", "ca_mpjpe", "pa_mpjpe",
    "me_pve", "ca_pve", "pa_pve", "rt_error",
    "sp_n_collisions", "sp_frac_buffer_filled",
    "sp_n_faces_colliding", "sp_frac_faces_colliding",
]
_CSV_GLOBAL_COLS = ["wa2_mpjpe", "waa_mpjpe", "rte", "rte_scaled", "jitter"]
_CSV_INTER_COLS = [
    "ip_n_collisions", "ip_frac_buffer_filled",
    "ip_n_faces_colliding", "ip_frac_faces_colliding",
]
_CSV_HEADER = (
    ["frame_idx", "img_basename", "human_id", "gid", "matched"]
    + _CSV_PER_HUMAN_COLS
    + _CSV_GLOBAL_COLS
    + _CSV_INTER_COLS
)
_SUMMARY_KEYS = [
    "ca_pve", "pa_pve", "me_pve",
    "ca_mpjpe", "pa_mpjpe", "me_mpjpe", "rt_error",
    "wa2_mpjpe", "waa_mpjpe", "rte", "rte_scaled", "jitter", "fs",
    "sp_n_collisions", "sp_frac_buffer_filled",
    "sp_n_faces_colliding", "sp_frac_faces_colliding",
    "ip_n_collisions", "ip_frac_buffer_filled",
    "ip_n_faces_colliding", "ip_frac_faces_colliding",
    "precision", "recall", "f1_score",
    "hh_sdf_total_depth_mm", "hh_sdf_intersection_ratio",
]


def _sample_dir_name(seq, tag):
    """Flatten a tagged seq id (slashes → '__') into a single safe dir name."""
    flat = seq.replace("/", "__").replace("\\", "__")
    return f"{tag}__{flat}"


def _align_global_to_frames(global_metrics, frame_idx_list):
    """Group eval_global's F-dim arrays back to per-frame scalars.

    eval_global indexes by matched-human-frame entries; a multi-person frame
    contributes >1 row to the F-dim. We average those rows back to the frame.

    - wa2_mpjpe / waa_mpjpe (F): assigned to frame_idx_list[i]
    - rte / rte_scaled (F-1):    pairwise; assigned to the later frame
                                 frame_idx_list[i+1]
    - jitter (F-3):              4-point finite-diff; assigned to
                                 frame_idx_list[i+3]
    - fs:                        sparse (contact-only); not frame-aligned
                                 here (kept only for the sequence summary)
    """
    out = defaultdict(lambda: defaultdict(list))
    if not frame_idx_list:
        return {}
    fi = list(frame_idx_list)
    F = len(fi)
    for name in ("wa2_mpjpe", "waa_mpjpe"):
        arr = global_metrics.get(name)
        if arr is None:
            continue
        for i, val in enumerate(arr):
            if i < F:
                out[fi[i]][name].append(float(val))
    for name in ("rte", "rte_scaled"):
        arr = global_metrics.get(name)
        if arr is None:
            continue
        for i, val in enumerate(arr):
            j = i + 1
            if j < F:
                out[fi[j]][name].append(float(val))
    arr = global_metrics.get("jitter")
    if arr is not None:
        for i, val in enumerate(arr):
            j = i + 3
            if j < F:
                out[fi[j]]["jitter"].append(float(val))
    return {int(f): {k: float(np.mean(vs)) for k, vs in d.items()}
            for f, d in out.items()}


_FRAC_AS_PCT_KEYS = {
    "sp_frac_buffer_filled", "sp_frac_faces_colliding",
    "ip_frac_buffer_filled", "ip_frac_faces_colliding",
}


def _summarize_metrics(metrics, counter):
    """Build the (total_humans, value_dict) tuple consumed by get_summary_log
    from an in-memory metrics dict (no _error_log parsing round-trip).

    Fractional metrics (sp_frac_*) are scaled by 100 here so the summary
    displays them as percentages — values stored in self.metrics and in CSV
    remain raw fractions in [0,1]."""
    total_humans = int(counter.get("n_human", 0))
    out = {}
    for name in _SUMMARY_KEYS:
        v = metrics.get(name)
        if v is None or (isinstance(v, (list, tuple)) and not v):
            out[name] = None
            continue
        if name in ("precision", "recall", "f1_score"):
            # Scalars set on self.metrics in finalize().
            try:
                out[name] = float(v)
            except (TypeError, ValueError):
                out[name] = None
        else:
            try:
                val = float(avg_per_human(v))
                if name in _FRAC_AS_PCT_KEYS:
                    val *= 100.0
                out[name] = val
            except Exception:
                out[name] = None
    return total_humans, out


_CSV_INTERPEN_PERFRAME_COLS = (
    ["frame_idx", "img_basename", "human_i", "human_j"] + _CSV_INTER_COLS
)


def write_interpen_per_frame(sample_dir, per_frame_records):
    """One row per (frame, human-pair) of inter-penetration metrics.

    Pair order matches itertools.combinations(range(n_pred), 2), which is
    what compute_hh_inter_penetration uses to fill its (P,) arrays."""
    import csv
    from itertools import combinations

    cols = _CSV_INTERPEN_PERFRAME_COLS
    out_path = os.path.join(sample_dir, "metrics_interpen_perframe.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for rec in per_frame_records:
            ip = rec.get("ip")
            n_pred = rec["n_pred"]
            if ip is None or n_pred < 2:
                continue
            pairs = list(combinations(range(n_pred), 2))
            for p_idx, (i, j) in enumerate(pairs):
                row = {c: "" for c in cols}
                row["frame_idx"] = rec["frame_idx"]
                row["img_basename"] = rec["img_basename"]
                row["human_i"] = i
                row["human_j"] = j
                for name in _CSV_INTER_COLS:
                    arr = ip.get(name)
                    if arr is not None and p_idx < len(arr):
                        row[name] = float(arr[p_idx])
                w.writerow([row[c] for c in cols])


def write_sample_artefacts(
    sample_dir, sample_id, sample_tag, counter, metrics,
    per_frame_records, global_per_frame, has_gt,
):
    """Write metrics_per_frame.csv + metrics_interpen_perframe.csv + summary.txt
    for one sample."""
    import csv

    csv_path = os.path.join(sample_dir, "metrics_per_frame.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(_CSV_HEADER)
        for rec in per_frame_records:
            f_idx = rec["frame_idx"]
            img = rec["img_basename"]
            n_pred = rec["n_pred"]
            n_matched = rec["n_matched"]
            sp = rec["sp"] or {}
            ip = rec.get("ip") or {}
            camcoord = rec["camcoord"] or {}
            matched_pid = rec["matched_pid"]
            matched_gid = rec["matched_gid"]
            pid_to_local = {int(p): k for k, p in enumerate(matched_pid)}

            for h in range(n_pred):
                row = {c: "" for c in _CSV_HEADER}
                row["frame_idx"] = f_idx
                row["img_basename"] = img
                row["human_id"] = h
                if h in pid_to_local:
                    k = pid_to_local[h]
                    row["gid"] = int(matched_gid[k])
                    row["matched"] = 1
                    if has_gt and camcoord:
                        for name in ("me_mpjpe", "ca_mpjpe", "pa_mpjpe",
                                     "me_pve", "ca_pve", "pa_pve", "rt_error"):
                            arr = camcoord.get(name)
                            if arr is not None and k < len(arr):
                                row[name] = float(arr[k])
                else:
                    row["matched"] = 0
                for name in ("sp_n_collisions", "sp_frac_buffer_filled",
                             "sp_n_faces_colliding", "sp_frac_faces_colliding"):
                    arr = sp.get(name)
                    if arr is not None and h < len(arr):
                        row[name] = float(arr[h])
                w.writerow([row[c] for c in _CSV_HEADER])

            # Frame-level aggregated 'ALL' row.
            agg = {c: "" for c in _CSV_HEADER}
            agg["frame_idx"] = f_idx
            agg["img_basename"] = img
            agg["human_id"] = "ALL"
            agg["matched"] = n_matched
            for name in ("sp_n_collisions", "sp_frac_buffer_filled",
                         "sp_n_faces_colliding", "sp_frac_faces_colliding"):
                arr = sp.get(name)
                if arr is not None and len(arr) > 0:
                    agg[name] = float(np.mean(arr))
            for name in _CSV_INTER_COLS:
                arr = ip.get(name)
                if arr is not None and len(arr) > 0:
                    agg[name] = float(np.mean(arr))
            if has_gt and camcoord:
                for name in ("me_mpjpe", "ca_mpjpe", "pa_mpjpe",
                             "me_pve", "ca_pve", "pa_pve", "rt_error"):
                    arr = camcoord.get(name)
                    if arr is not None and len(arr) > 0:
                        agg[name] = float(np.mean(arr))
            g = global_per_frame.get(f_idx, {})
            for name in _CSV_GLOBAL_COLS:
                if name in g:
                    agg[name] = g[name]
            w.writerow([agg[c] for c in _CSV_HEADER])

    write_interpen_per_frame(sample_dir, per_frame_records)

    total_humans, summary_vals = _summarize_metrics(metrics, counter)
    n_frames = len(per_frame_records)
    n_pred_total = sum(r["n_pred"] for r in per_frame_records)
    body = get_summary_log((total_humans, summary_vals))
    header = (
        f"Sample: {sample_id}\n"
        f"Tag: {sample_tag}\n"
        f"Frames: {n_frames}\n"
        f"Predicted humans (total): {n_pred_total}\n"
        f"Matched humans (total):  {total_humans}\n"
        f"\n"
    )
    with open(os.path.join(sample_dir, "summary.txt"), "w") as f:
        f.write(header + body)


def write_run_summary(run_dir):
    """Aggregate every sample under run_dir into metrics_per_video.csv and a
    top-level summary.txt. Rank-0 only."""
    import csv

    samples = []
    for name in sorted(os.listdir(run_dir)):
        sub = os.path.join(run_dir, name)
        sample_summary = os.path.join(sub, "summary.txt")
        sample_csv = os.path.join(sub, "metrics_per_frame.csv")
        if not (os.path.isdir(sub) and os.path.isfile(sample_summary)
                and os.path.isfile(sample_csv)):
            continue
        samples.append((name, sub))

    if not samples:
        return

    video_csv_cols = (
        ["sample_id", "tag", "n_frames", "n_matched_humans"]
        + _SUMMARY_KEYS
    )
    video_csv_path = os.path.join(run_dir, "metrics_per_video.csv")
    overall_weighted_sums = {k: 0.0 for k in _SUMMARY_KEYS}
    overall_weight = {k: 0 for k in _SUMMARY_KEYS}
    overall_humans = 0

    with open(video_csv_path, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(video_csv_cols)
        for sample_id, sub in samples:
            parsed = _parse_sample_summary(os.path.join(sub, "summary.txt"))
            row = {c: "" for c in video_csv_cols}
            row["sample_id"] = sample_id
            row["tag"] = parsed.get("tag", "")
            row["n_frames"] = parsed.get("n_frames", "")
            row["n_matched_humans"] = parsed.get("total_humans", 0)
            for k in _SUMMARY_KEYS:
                v = parsed["values"].get(k)
                if v is not None:
                    row[k] = v
                    overall_weighted_sums[k] += v * parsed.get("total_humans", 0)
                    overall_weight[k] += parsed.get("total_humans", 0)
            overall_humans += parsed.get("total_humans", 0)
            w.writerow([row[c] for c in video_csv_cols])

    overall = {}
    for k in _SUMMARY_KEYS:
        overall[k] = (overall_weighted_sums[k] / overall_weight[k]
                      if overall_weight[k] > 0 else None)

    body = get_summary_log((overall_humans, overall))
    with open(os.path.join(run_dir, "summary.txt"), "w") as f:
        f.write(f"Samples: {len(samples)}\n\n{body}")


def _parse_sample_summary(path):
    """Read a per-sample summary.txt and pull back the values we need to
    populate metrics_per_video.csv. Robust to missing/N/A entries.

    Section-aware: the Self-Penetration and Human-Human Penetration blocks
    reuse the same labels ("N-Collisions", "Buffer-Used (%)", ...). A flat
    label map would let the later (Human-Human) block overwrite the Self-Pen
    values and would never populate ip_* at all, so we track the current
    section header and resolve the shared labels per section.
    """
    info = {"tag": "", "n_frames": 0, "total_humans": 0, "values": {}}

    # Labels that are unique across the whole summary -> key.
    flat_labels = {
        "PVE": "ca_pve", "PA-PVE": "pa_pve", "Metric-PVE": "me_pve",
        "MPJPE": "ca_mpjpe", "PA-MPJPE": "pa_mpjpe",
        "Metric-MPJPE": "me_mpjpe", "Root-Error": "rt_error",
        "W-MPJPE": "wa2_mpjpe", "WA-MPJPE": "waa_mpjpe",
        "RTE": "rte", "Scaled-RTE": "rte_scaled",
        "Jitter": "jitter", "Foot-Sliding": "fs",
        "Total Depth (mm)": "hh_sdf_total_depth_mm",
        "Intersection Ratio %": "hh_sdf_intersection_ratio",
        "Precision": "precision", "Recall": "recall", "F1-Score": "f1_score",
    }
    # Labels reused across penetration blocks, resolved by section. Keyed by a
    # substring uniquely identifying the section header line.
    section_labels = {
        "Self-Penetration": {
            "N-Collisions": "sp_n_collisions",
            "Buffer-Used (%)": "sp_frac_buffer_filled",
            "N-Faces-Coll": "sp_n_faces_colliding",
            "Faces-Coll (%)": "sp_frac_faces_colliding",
        },
        "Human-Human Penetration": {
            "N-Collisions": "ip_n_collisions",
            "Buffer-Used (%)": "ip_frac_buffer_filled",
            "N-Faces-Coll": "ip_n_faces_colliding",
            "Faces-Coll (%)": "ip_frac_faces_colliding",
        },
    }
    # Keys printed via fmt_pct (value*100) in get_summary_log; divide back to a
    # raw fraction so the run-level re-aggregation + fmt_pct don't double-scale.
    pct_display_keys = {"hh_sdf_intersection_ratio"}

    def store(key, raw):
        if raw == "N/A":
            return
        try:
            v = float(raw)
        except ValueError:
            return
        if key in pct_display_keys:
            v /= 100.0
        info["values"][key] = v

    section = None
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("Tag:"):
                info["tag"] = s.split(":", 1)[1].strip()
                continue
            if s.startswith("Frames:"):
                try:
                    info["n_frames"] = int(s.split(":", 1)[1].strip())
                except ValueError:
                    pass
                continue
            if s.startswith("Total Humans:"):
                try:
                    info["total_humans"] = int(s.split(":", 1)[1].strip())
                except ValueError:
                    pass
                continue
            # Section header? (e.g. "Self-Penetration Metrics (per human):")
            new_section = next(
                (sec for sec in section_labels if s.startswith(sec)), None
            )
            if new_section is not None:
                section = new_section
                continue
            if ":" not in s:
                continue
            label, rest = s.split(":", 1)
            label = label.strip()
            rest = rest.strip()
            # A header line for any other section (ends with ':' and carries no
            # value) clears the active penetration section so the unambiguous
            # flat labels below it aren't mis-attributed.
            if rest == "":
                section = None
                continue
            if section is not None and label in section_labels[section]:
                store(section_labels[section][label], rest)
            elif label in flat_labels:
                store(flat_labels[label], rest)
    return info


class EvalChunkProcessor:
    """Streams the per-sequence post-processing + metric computation one chunk
    at a time. Carries minimal state across chunks (cumulative camera-pose
    base, overlap-drop boundary flag, frame counter, accumulating
    counter/metrics/global_batch). The chunk's fp32 pred/gt tensors are
    freed before the next chunk runs.

    Mirrors the body of the previous prepare_output + the per-frame metric
    body in eval_smpl_error (launch.py:308-385) byte-for-byte when the
    streaming pose recovery hits the no-reset path (which is the common
    case at default reset_interval).
    """

    def __init__(
        self, args, smpl_model, smpl_layer, pelvis_idx, mhmr_img_res,
        is_global, save_dir, seq, subsample, filelist=None, has_gt=True,
    ):
        from dust3r.utils.streaming import streaming_pose_recovery
        from dust3r.utils.camera import pose_encoding_to_camera
        from dust3r.post_process import estimate_focal_knowing_depth
        from dust3r.utils.image import unpad_image
        from dust3r.utils.geometry import perspective_projection, geotrf
        from post_optimization import optimize_frame_inplace

        self._streaming_pose_recovery = streaming_pose_recovery
        self._pose_encoding_to_camera = pose_encoding_to_camera
        self._estimate_focal_knowing_depth = estimate_focal_knowing_depth
        self._optimize_frame_inplace = optimize_frame_inplace
        self._unpad_image = unpad_image
        self._perspective_projection = perspective_projection
        self._geotrf = geotrf

        if args.solve_pose:
            raise NotImplementedError(
                "--solve_pose is not supported in streaming mode (procrustes is global)."
            )

        self.args = args
        self.smpl_model = smpl_model
        self.smpl_layer = smpl_layer
        self.pelvis_idx = pelvis_idx
        self.mhmr_img_res = mhmr_img_res
        self.is_global = is_global
        self.save_dir = save_dir
        self.seq = seq
        self.subsample = subsample
        self.filelist = filelist
        self.has_gt = has_gt

        # Cross-chunk state.
        self.pose_base = torch.eye(4)
        self.any_reset_seen = False
        self.prev_chunk_last_reset = False
        self.frame_counter = 0

        # Joint post-optimization config.
        self.optimize = getattr(args, "optimize", False)
        self.eval_hh_sdf = getattr(args, "eval_hh_sdf", True)
        self.opt_max_iters = getattr(args, "opt_max_iters", 100)
        self.opt_lr = getattr(args, "opt_lr", 5e-3)
        self.opt_hh_weight = getattr(args, "opt_hh_weight", 1e3)
        self.opt_selfpen_weight = getattr(args, "opt_selfpen_weight", 1e3)
        self.opt_pose_prior_weight = getattr(args, "opt_pose_prior_weight", 1e2)
        self.opt_transl_prior_weight = getattr(args, "opt_transl_prior_weight", 1.0)
        self.opt_converge_below = getattr(args, "opt_converge_below", 1e-6)
        self.vsmpl_device = args.vsmpl_device

        # Accumulators across chunks.
        self.counter = Counter()
        self.metrics = defaultdict(list)
        self.global_batch = []
        # Per-entry frame index parallel to self.global_batch (one entry per
        # matched-human in a frame), so that eval_global's F-dim arrays can
        # later be back-aligned to frame_idx.
        self.global_batch_frame_idx = []
        # Per-frame structured records consumed by the CSV writer.
        self.per_frame_records = []

        # Replay-bundle buffers — only filled when args.save_replay. Same
        # shapes/dtypes as demo.py's ChunkProcessor viewer payload so the
        # pickle is byte-compatible with replay.py.
        self.replay_pts3ds = []
        self.replay_colors = []
        self.replay_conf = []
        self.replay_msks = []
        self.replay_verts = []
        self.replay_smpl_id = []
        self.replay_focal_chunks = []
        self.replay_pp_chunks = []
        self.replay_R_chunks = []
        self.replay_t_chunks = []
        self.replay_H = None
        self.replay_W = None

    def _process_pred(self, chunk_pred, reset_mask):
        """Per-chunk version of the old prepare_output body. Returns a pred
        dict with the same keys: K, T_c2w (concatenated [B, ...]) and SMPL
        params as per-frame lists."""
        pts3ds_self_to_save = [p["pts3d_in_self_view"] for p in chunk_pred]
        conf_self_ls = [p["conf_self"] for p in chunk_pred]
        pts3ds_self = torch.cat(pts3ds_self_to_save, 0)

        raw_poses = [
            self._pose_encoding_to_camera(p["camera_pose"].clone())
            for p in chunk_pred
        ]  # list of [1, 4, 4]
        # Streaming pose recovery: when no reset has fired anywhere, raw_poses
        # are returned unchanged (bit-exact with the original no-reset branch).
        pr_poses, self.pose_base, self.any_reset_seen = self._streaming_pose_recovery(
            raw_poses, reset_mask, self.pose_base, self.any_reset_seen,
        )
        pr_poses_cat = torch.cat(pr_poses, 0)  # [B, 4, 4]

        B, H, W, _ = pts3ds_self.shape
        pp = (
            torch.tensor([W // 2, H // 2], device=pts3ds_self.device)
            .float()
            .repeat(B, 1)
            .reshape(B, 2)
        )
        focal = self._estimate_focal_knowing_depth(
            pts3ds_self, pp, focal_mode="weiszfeld",
        )

        intrinsics = torch.eye(3, device=pp.device).unsqueeze(0).repeat(B, 1, 1)
        intrinsics[:, 0, 0] = focal
        intrinsics[:, 1, 1] = focal
        intrinsics[:, [0, 1], 2] = pp

        pred = {}
        pred['T_c2w'] = pr_poses_cat
        pred['K'] = intrinsics
        pred['shape'] = [
            p.get("smpl_shape", torch.empty(1, 0, 10))[0] for p in chunk_pred
        ]
        pred['rotvec'] = [
            roma.rotmat_to_rotvec(
                p.get("smpl_rotmat", torch.empty(1, 0, 53, 3, 3))[0]
            )
            for p in chunk_pred
        ]
        pred['transl'] = [
            p.get("smpl_transl", torch.empty(1, 0, 3))[0] for p in chunk_pred
        ]
        pred['expression'] = [
            p.get("smpl_expression", [None])[0] for p in chunk_pred
        ]
        pred['loc'] = [
            p.get("smpl_loc", torch.empty(1, 0, 2))[0] for p in chunk_pred
        ]

        if self.args.save or self.args.save_replay:
            has_mask = "msk" in chunk_pred[0]
            if has_mask:
                msks = [p["msk"][..., 0] for p in chunk_pred]
                msks = [self._unpad_image(m, [H, W]) for m in msks]
            else:
                msks = [torch.zeros(1, H, W) for _ in range(B)]
            pred['pts3d_self'] = pts3ds_self_to_save
            pred['conf_self'] = conf_self_ls
            pred['msk'] = msks

        return pred

    def _process_gt(self, chunk_views):
        """Per-chunk version of the old prepare_gt body."""
        gt = defaultdict(list)
        intrinsics = [v["camera_intrinsics"] for v in chunk_views]
        K_mhmr = [v["K_mhmr"] for v in chunk_views]
        camera_pose = [v["camera_pose"] for v in chunk_views]
        imgs = [v["img"] for v in chunk_views]
        gt['K'] = torch.cat(intrinsics, 0)
        gt['K_mhmr'] = torch.cat(K_mhmr, 0)
        gt['T_c2w'] = torch.cat(camera_pose, 0)
        gt['img'] = torch.cat(imgs, 0)
        if 'T_w2c' in chunk_views[0]:
            T_w2c_list = [v["T_w2c"] for v in chunk_views]
            gt['T_w2c'] = torch.cat(T_w2c_list, 0)
        for v in chunk_views:
            smpl_mask = v["smpl_mask"]
            gt['v3d_c'].append(v["smpl_v3d_c"][smpl_mask])
            gt['j3d_c'].append(v["smpl_j3d_c"][smpl_mask])
            gt['v3d_w'].append(v["smpl_v3d_w"][smpl_mask])
            gt['j3d_w'].append(v["smpl_j3d_w"][smpl_mask])
            gt['v2d'].append(v["smpl_v2d"][smpl_mask])
            gt['j2d'].append(v["smpl_j2d"][smpl_mask])
        return gt

    def process_chunk(self, chunk_pred, chunk_views):
        """Drop overlap views at the chunk boundary, build pred + gt for the
        chunk, run the per-frame metric body, accumulate counter / metrics /
        global_batch."""
        if not chunk_pred:
            return

        # Step A — cross-chunk overlap drop. Mirrors the original
        # prepare_output's `shifted_reset_mask` logic, with the leading edge
        # carried across chunks via self.prev_chunk_last_reset.
        local_reset = torch.cat([v["reset"] for v in chunk_views], 0)  # [B_in]
        prev_last_for_next = bool(local_reset[-1].item())
        shifted = torch.cat(
            [torch.tensor([self.prev_chunk_last_reset]), local_reset[:-1]], dim=0
        )
        keep = ~shifted
        chunk_pred = [p for p, k in zip(chunk_pred, keep.tolist()) if k]
        chunk_views = [v for v, k in zip(chunk_views, keep.tolist()) if k]
        reset_mask = local_reset[keep]
        self.prev_chunk_last_reset = prev_last_for_next
        if not chunk_pred:
            return

        B = len(chunk_pred)

        # Step B — build pred + gt for this chunk.
        pred = self._process_pred(chunk_pred, reset_mask)
        gt = self._process_gt(chunk_views)

        # Step C — per-frame metric loop (mirrors launch.py:311-385).
        K_to_proj = gt['K'] if self.args.is_naive else pred['K']
        T_c2w = pred['T_c2w']

        for f_id_local in range(B):
            f_id_global = self.frame_counter + f_id_local
            n_humans_i = pred['shape'][f_id_local].shape[0]

            sp_dict = None
            ip_dict = None
            ip_sdf_dict = None
            if n_humans_i > 0:
                if self.optimize:
                    # Single joint post-optimization pass. The hh term
                    # naturally evaluates to 0 on single-person frames (no
                    # pairs), so this call is safe for both EMDB (n=1) and
                    # 3DPW (n>=2). Mutates pred['rotvec'] and pred['transl']
                    # in place so downstream metrics see the optimized values.
                    rv_opt, transl_opt = self._optimize_frame_inplace(
                        self.smpl_layer,
                        pred['rotvec'][f_id_local],
                        pred['shape'][f_id_local],
                        pred['transl'][f_id_local],
                        expression=pred['expression'][f_id_local],
                        device=torch.device(self.vsmpl_device),
                        max_iters=self.opt_max_iters,
                        lr=self.opt_lr,
                        hh_weight=self.opt_hh_weight,
                        selfpen_weight=self.opt_selfpen_weight,
                        pose_prior_weight=self.opt_pose_prior_weight,
                        transl_prior_weight=self.opt_transl_prior_weight,
                        converge_below=self.opt_converge_below,
                        log=False,
                    )
                    pred['rotvec'][f_id_local] = rv_opt.to(
                        pred['rotvec'][f_id_local].device
                    )
                    pred['transl'][f_id_local] = transl_opt.to(
                        pred['transl'][f_id_local].device
                    )
                pred_v3d_c = get_pred_smpl(
                    pred, gt, f_id_local, self.args.is_naive,
                    self.smpl_layer, self.mhmr_img_res, K_to_proj,
                )
                pred_v3d_c = self.smpl_model.smplx2smpl @ pred_v3d_c
                sp_dict, sp_faces = compute_self_penetration(
                    pred_v3d_c, self.smpl_model.smpl_faces['smpl'],
                    return_face_indices=True,
                )
                for k, v in sp_dict.items():
                    self.metrics[k].append(v)
                if n_humans_i >= 2:
                    ip_dict = compute_hh_inter_penetration(
                        pred_v3d_c, self.smpl_model.smpl_faces['smpl'],
                        sp_faces,
                    )
                    for k, v in ip_dict.items():
                        self.metrics[k].append(v)

                    # SDF-based hh metric (complement to the BVH polygon test).
                    # Runs on SMPL-X params directly -- VolumetricSMPL is keyed
                    # on SMPL-X joints/full_pose, not the SMPL-mapped verts.
                    if self.eval_hh_sdf:
                        ip_sdf_dict = compute_hh_sdf_penetration(
                            self.smpl_layer.bm_x,
                            pred['rotvec'][f_id_local],
                            pred['shape'][f_id_local],
                            pred['transl'][f_id_local],
                            expression=pred['expression'][f_id_local],
                        )
                        for k, v in ip_sdf_dict.items():
                            self.metrics[k].append(v)
                pred_j3d_c = self.smpl_model.j_regressor @ pred_v3d_c
                pr_j2d = self._perspective_projection(
                    pred_j3d_c, K_to_proj[f_id_local].expand(n_humans_i, -1, -1),
                )
            else:
                pred_v3d_c = torch.empty(0, 6890, 3, dtype=torch.float32)
                pr_j2d = torch.empty(0, 24, 2, dtype=torch.float32)

            if self.has_gt:
                bestMatch, update = match_2d(pr_j2d, gt['j2d'][f_id_local])
                self.counter.update(update)
            else:
                # No GT: treat every predicted human as its own match so
                # the downstream pred-only metrics (jitter, ...) run.
                bestMatch = (
                    np.stack([np.arange(n_humans_i)] * 2, axis=1)
                    if n_humans_i > 0 else np.empty((0, 2), dtype=int)
                )

            camcoord_metrics = None
            if len(bestMatch) > 0:
                self.counter.update({'n_human': len(bestMatch)})
                pid, gid = bestMatch[:, 0], bestMatch[:, 1]

                if self.has_gt:
                    camcoord_batch = {
                        "pred_j3d": pred_j3d_c[pid],
                        "target_j3d": gt['j3d_c'][f_id_local][gid],
                        "pred_v3d": pred_v3d_c[pid],
                        "target_v3d": gt['v3d_c'][f_id_local][gid],
                    }
                    camcoord_metrics = eval_camcoord(camcoord_batch, self.pelvis_idx)
                    for k, v in camcoord_metrics.items():
                        self.metrics[k].append(v)

                if self.is_global:
                    expand = lambda x: x.expand(len(bestMatch), -1, -1)
                    entry = {
                        "pred_j3d": self._geotrf(
                            expand(T_c2w[f_id_local]), pred_j3d_c[pid],
                        ),
                        "pred_v3d": self._geotrf(
                            expand(T_c2w[f_id_local]), pred_v3d_c[pid],
                        ),
                    }
                    if self.has_gt:
                        entry["target_j3d"] = gt['j3d_w'][f_id_local][gid]
                        entry["target_v3d"] = gt['v3d_w'][f_id_local][gid]
                    self.global_batch.append(entry)
                    self.global_batch_frame_idx.extend(
                        [f_id_global] * len(bestMatch)
                    )

            img_basename = (
                os.path.basename(self.filelist[f_id_global])
                if self.filelist is not None and f_id_global < len(self.filelist)
                else ""
            )
            self.per_frame_records.append({
                "frame_idx": f_id_global,
                "img_basename": img_basename,
                "n_pred": int(n_humans_i),
                "n_matched": int(len(bestMatch)),
                "sp": sp_dict,                  # per-predicted-human dict or None
                "ip": ip_dict,                  # per-pair dict or None (n_humans>=2)
                "camcoord": camcoord_metrics,   # per-matched-human dict or None
                "matched_pid": (bestMatch[:, 0].astype(int)
                                if len(bestMatch) > 0 else np.empty(0, dtype=int)),
                "matched_gid": (bestMatch[:, 1].astype(int)
                                if len(bestMatch) > 0 else np.empty(0, dtype=int)),
            })

            if self.args.save_replay:
                # Build the per-frame viewer payload — same shapes/dtypes as
                # demo.py's ChunkProcessor (demo.py:622-639) so the resulting
                # scene_bundle is byte-compatible with replay.py.
                pose_i = pred['T_c2w'][f_id_local].unsqueeze(0)         # [1, 4, 4]
                pts_world_i = self._geotrf(
                    pose_i, pred['pts3d_self'][f_id_local],
                )                                                      # [1, H, W, 3]
                color_4d = (
                    0.5 * (gt['img'][f_id_local:f_id_local + 1]
                           .permute(0, 2, 3, 1) + 1.0)
                ).cpu().numpy()                                        # [1, H, W, 3]
                self.replay_pts3ds.append(
                    pts_world_i.detach().cpu().numpy().astype(np.float16)
                )
                self.replay_colors.append(
                    (color_4d.clip(0, 1) * 255 + 0.5).astype(np.uint8)
                )
                self.replay_conf.append(
                    pred['conf_self'][f_id_local].detach().cpu()
                    .numpy().astype(np.float16)
                )
                self.replay_msks.append(
                    pred['msk'][f_id_local].detach().cpu()
                    .numpy().astype(np.float16)
                )
                if n_humans_i > 0:
                    vert_world = self._geotrf(
                        pose_i, pred_v3d_c.unsqueeze(0),
                    )[0]                                               # (N, V, 3)
                    self.replay_verts.append(
                        vert_world.detach().cpu().numpy()
                    )
                else:
                    self.replay_verts.append(
                        np.empty((0, 6890, 3), dtype=np.float32)
                    )
                smpl_id_t = chunk_pred[f_id_local].get(
                    'smpl_id', torch.empty(1, 0),
                )[0]
                self.replay_smpl_id.append(smpl_id_t.cpu().numpy())

            if self.args.save:
                color = 0.5 * (gt['img'][f_id_local].permute(1, 2, 0) + 1.0)
                out_dir = f"{self.save_dir}/{self.seq}/{f_id_global:06d}"
                for k in ["pts3d", "conf", "color", "camera", "smpl", "mask"]:
                    os.makedirs(os.path.join(out_dir, k), exist_ok=True)
                np.save(
                    os.path.join(out_dir, "pts3d", f"{f_id_global:06d}.npy"),
                    pred['pts3d_self'][f_id_local],
                )
                np.save(
                    os.path.join(out_dir, "conf", f"pred_{f_id_global:06d}.npy"),
                    pred['conf_self'][f_id_local],
                )
                np.save(
                    os.path.join(out_dir, "color", f"{f_id_global:06d}.npy"), color,
                )
                np.save(
                    os.path.join(out_dir, "mask", f"pred_{f_id_global:06d}.npy"),
                    pred['msk'][f_id_local],
                )
                np.savez(
                    os.path.join(out_dir, "camera", f"pred_{f_id_global:06d}.npz"),
                    pose=pred['T_c2w'][f_id_local], K=pred['K'][f_id_local],
                )
                np.savez(
                    os.path.join(out_dir, "camera", f"gt_{f_id_global:06d}.npz"),
                    pose=gt['T_c2w'][f_id_local], K=gt['K'][f_id_local],
                )
                if len(bestMatch) > 0:
                    np.save(
                        os.path.join(out_dir, "smpl", f"pred_{f_id_global:06d}.npy"),
                        pred_v3d_c[pid],
                    )
                    if self.has_gt:
                        np.save(
                            os.path.join(out_dir, "smpl", f"gt_{f_id_global:06d}.npy"),
                            gt['v3d_c'][f_id_local][gid],
                        )
                else:
                    np.save(
                        os.path.join(out_dir, "smpl", f"pred_{f_id_global:06d}.npy"),
                        pred_v3d_c,
                    )
                    if self.has_gt:
                        np.save(
                            os.path.join(out_dir, "smpl", f"gt_{f_id_global:06d}.npy"),
                            gt['v3d_c'][f_id_local],
                        )

            if self.args.vis:
                img_path = (
                    self.filelist[f_id_global]
                    if self.filelist is not None and f_id_global < len(self.filelist)
                    else None
                )
                visualize(
                    save_dir=f"{self.save_dir}/{self.seq}",
                    img_path=img_path,
                    view=gt['img'][f_id_local],
                    gt_v3d_c=gt['v3d_c'][f_id_local],
                    pred_v3d_c=pred_v3d_c,
                    K_to_proj=K_to_proj[f_id_local],
                    gt_K=gt['K'][f_id_local],
                    bestMatch=bestMatch,
                    smpl_face=self.smpl_model.smpl_faces['smpl'],
                )

        if self.args.save_replay:
            # Per-chunk camera arrays — same layout demo's ChunkProcessor uses
            # (demo.py:642-647). focal/pp/R/t concatenate cleanly across chunks
            # in finalize_replay.
            K = pred['K']
            T = pred['T_c2w']
            self.replay_focal_chunks.append(
                K[:, 0, 0].detach().cpu().numpy().astype(np.float32)
            )
            self.replay_pp_chunks.append(
                K[:, :2, 2].detach().cpu().numpy().astype(np.float32)
            )
            self.replay_R_chunks.append(
                T[:, :3, :3].detach().cpu().numpy().astype(np.float32)
            )
            self.replay_t_chunks.append(
                T[:, :3, 3].detach().cpu().numpy().astype(np.float32)
            )

        self.frame_counter += B

    def finalize_replay(self, smpl_faces, size):
        """Assemble the scene_bundle pickled (gzipped) to {sample_dir}/replay.pkl.gz.

        Mirrors demo.py:685-695 — concatenates the per-chunk camera arrays
        into the single cam_dict the viewer expects, and returns the dict
        the replay.py loader/SceneHumanViewer constructor consumes."""
        cam_dict = {
            "focal": np.concatenate(self.replay_focal_chunks, 0)
                if self.replay_focal_chunks
                else np.empty(0, dtype=np.float32),
            "pp": np.concatenate(self.replay_pp_chunks, 0)
                if self.replay_pp_chunks
                else np.empty((0, 2), dtype=np.float32),
            "R": np.concatenate(self.replay_R_chunks, 0)
                if self.replay_R_chunks
                else np.empty((0, 3, 3), dtype=np.float32),
            "t": np.concatenate(self.replay_t_chunks, 0)
                if self.replay_t_chunks
                else np.empty((0, 3), dtype=np.float32),
        }
        return {
            "pts3ds": self.replay_pts3ds,
            "colors": self.replay_colors,
            "conf": self.replay_conf,
            "msks": self.replay_msks,
            "verts": self.replay_verts,
            "smpl_id": self.replay_smpl_id,
            "smpl_faces": smpl_faces,
            "cam_dict": cam_dict,
            "size": size,
        }

    def finalize(self):
        """Compute precision/recall/F1 (when GT is available) and, if
        is_global, eval_global on the accumulated buffer. Returns
        (counter, metrics, per_frame_records, global_per_frame) for the
        new CSV/summary writers; the first two also feed back-compat
        write_log."""
        if self.has_gt:
            self.metrics['precision'], self.metrics['recall'], self.metrics['f1_score'] = compute_prf1(
                self.counter['count'], self.counter['miss'], self.counter['fp'],
            )
        global_per_frame = {}
        if self.is_global and self.global_batch:
            global_batch_cat = {
                k: torch.cat([b[k] for b in self.global_batch])
                for k in self.global_batch[0]
            }
            global_metrics = eval_global(
                global_batch_cat, self.subsample, pred_only=not self.has_gt,
            )
            for k, v in global_metrics.items():
                self.metrics[k].append(v)
            global_per_frame = _align_global_to_frames(
                global_metrics, self.global_batch_frame_idx,
            )
        return self.counter, self.metrics, self.per_frame_records, global_per_frame


def eval_smpl_error(args, model, smpl_model, smpl_layer, save_dir=None):
    from dust3r.utils.streaming import frame_iter_from_loader

    metadata = dataset_metadata.get(args.eval_dataset)
    img_path = metadata["img_path"]
    mhmr_img_res = getattr(model, "mhmr_img_res", None)
    subsample = metadata.get("subsample", 1)
    is_global = metadata["is_global"](metadata.get("split", ""))
    pelvis_idx = smpl_model.pelvis_idx

    if args.eval_dataset == "custom":
        if not args.seq_list_file:
            raise RuntimeError(
                "--seq_list_file is required when --eval_dataset is 'custom'"
            )
        metadata["seq_list_file"] = args.seq_list_file
        from eval.global_human.metadata import _CUSTOM_REGISTRY

    seq_list, seq_to_images, annots = get_seq_list(metadata, img_path)

    if save_dir is None:
        save_dir = args.output_dir

    distributed_state = PartialState()
    model.to(distributed_state.device)
    device = distributed_state.device

    keep_keys = {"img", "img_mask", "true_shape", "img_mhmr", "reset", "update", "K_mhmr"}

    with distributed_state.split_between_processes(seq_list) as seqs:
        if len(seq_list) < distributed_state.num_processes:
            if distributed_state.process_index >= len(seq_list):
                seqs = []
        error_log_path = f"{save_dir}/_error_log_{distributed_state.process_index}.txt"

        for seq_idx, seq in enumerate(tqdm(seqs)):
            try:
                print(f"Evaluating sequence: {seq}")

                # Per-sample output dir (tag__seq). Computed up front so that
                # --skip_existing can short-circuit a sequence that a prior,
                # interrupted run already finished -- before any inference.
                sample_tag = (
                    _CUSTOM_REGISTRY[seq]["tag"]
                    if args.eval_dataset == "custom"
                    else args.eval_dataset
                )
                sample_id = _sample_dir_name(seq, sample_tag)
                sample_dir = os.path.join(save_dir, sample_id)
                if args.skip_existing and os.path.exists(
                    os.path.join(sample_dir, "summary.txt")
                ):
                    print(f"  skip_existing: {sample_id} already evaluated")
                    continue

                filelist, sampled_indices = get_file_list(metadata, img_path, seq, seq_to_images)
                if args.max_frames is not None:
                    filelist = filelist[:args.max_frames]
                    sampled_indices = sampled_indices[:args.max_frames]

                # Build per-sequence dataset, loader, and chunk processor.
                get_view_func = metadata.get("get_view_func", None)
                mask_path_func = metadata.get("mask_path_func", None)
                mask_path_list = mask_path_func(filelist) if mask_path_func is not None else []

                dataset = EvalFrameDataset(
                    img_paths=filelist,
                    msk_paths=mask_path_list,
                    size=args.size,
                    crop=not args.no_crop,
                    load_func=get_view_func,
                    annots=annots,
                    sampled_indices=sampled_indices,
                    reset_interval=args.reset_interval,
                    crop_res=args.crop_res,
                )
                loader = torch.utils.data.DataLoader(
                    dataset, batch_size=None, num_workers=args.num_workers,
                    pin_memory=True, persistent_workers=(args.num_workers > 0),
                    collate_fn=lambda x: x,
                )

                # Per-sequence has_gt + dataset hint used for the GT-enrichment
                # call. For the 'custom' dataset, lines tagged 'video' have no
                # GT; EMDB-tagged lines reuse the EMDB GT path. Video frames
                # still need K_mhmr / img_mhmr from update_smpl_gt_eval, so
                # we route them through the emdb path with an empty smpl_mask
                # (no-op SMPL forward).
                if args.eval_dataset == "custom":
                    seq_has_gt = _CUSTOM_REGISTRY[seq]["tag"] == "emdb"
                    gt_dataset_hint = "emdb2"
                else:
                    seq_has_gt = True
                    gt_dataset_hint = args.eval_dataset

                processor = EvalChunkProcessor(
                    args=args, smpl_model=smpl_model, smpl_layer=smpl_layer,
                    pelvis_idx=pelvis_idx, mhmr_img_res=mhmr_img_res,
                    is_global=is_global, save_dir=save_dir, seq=seq,
                    subsample=subsample, filelist=filelist, has_gt=seq_has_gt,
                )

                # Streaming inference + chunk processing. Per-frame: enrich GT
                # via update_smpl_gt_eval, strip to inference-only keys, run
                # forward_step, accumulate one chunk's worth, flush.
                state_args, trackers = None, None
                chunk_pred, chunk_views = [], []
                with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
                    for view in frame_iter_from_loader(loader):
                        smpl_model.update_smpl_gt_eval([view], gt_dataset_hint)
                        inf_view = {k: view[k] for k in keep_keys if k in view}
                        res, state_args, trackers = model.forward_step(
                            inf_view, device,
                            state_args=state_args, trackers=trackers,
                            use_ttt3r=args.use_ttt3r,
                        )
                        chunk_pred.append(res)
                        chunk_views.append(view)
                        if len(chunk_pred) >= args.chunk_size:
                            processor.process_chunk(chunk_pred, chunk_views)
                            chunk_pred.clear()
                            chunk_views.clear()
                            gc.collect()
                            torch.cuda.empty_cache()
                    if chunk_pred:
                        processor.process_chunk(chunk_pred, chunk_views)
                        chunk_pred.clear()
                        chunk_views.clear()

                counter, metrics, per_frame_records, global_per_frame = (
                    processor.finalize()
                )

                torch.cuda.empty_cache()

                # Write to error log after each sequence (back-compat).
                os.makedirs(save_dir, exist_ok=True)
                write_log(error_log_path, args.eval_dataset, seq, counter, metrics)

                # New per-sample CSV + summary artefacts. (sample_tag /
                # sample_id / sample_dir are computed at the top of the loop
                # so --skip_existing can short-circuit before inference.)
                os.makedirs(sample_dir, exist_ok=True)
                write_sample_artefacts(
                    sample_dir=sample_dir,
                    sample_id=sample_id,
                    sample_tag=sample_tag,
                    counter=counter,
                    metrics=metrics,
                    per_frame_records=per_frame_records,
                    global_per_frame=global_per_frame,
                    has_gt=seq_has_gt,
                )

                if args.save_replay:
                    import gzip
                    import pickle
                    bundle = processor.finalize_replay(
                        smpl_faces=smpl_model.smpl_faces['smpl'],
                        size=args.size,
                    )
                    replay_path = os.path.join(sample_dir, "replay.pkl.gz")
                    with gzip.open(replay_path, "wb", compresslevel=6) as f:
                        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
                    del bundle

                del processor, dataset, loader, counter, metrics
                del per_frame_records, global_per_frame
                del filelist, sampled_indices, state_args, trackers
                gc.collect()


            except Exception as e:
                print(f"Exception in sequence {seq}: {str(e)}")
                if "out of memory" in str(e):
                    torch.cuda.empty_cache()
                    with open(error_log_path, "a") as f:
                        f.write(
                            f"OOM error in sequence {seq}, skipping this sequence.\n"
                        )
                    print(f"OOM error in sequence {seq}, skipping...")
                elif "Degenerate covariance rank" in str(
                    e
                ) or "Eigenvalues did not converge" in str(e):
                    with open(error_log_path, "a") as f:
                        f.write(f"Exception in sequence {seq}: {str(e)}\n")
                    print(f"Traj evaluation error in sequence {seq}, skipping.")
                else:
                    raise e

    distributed_state.wait_for_everyone()
    torch.cuda.empty_cache()

    results = process_directory(save_dir)
    summary = calculate_averages(results)

    if distributed_state.is_main_process:
        with open(f"{save_dir}/_error_log.txt", "a") as f:
            for i in range(distributed_state.num_processes):
                if not os.path.exists(f"{save_dir}/_error_log_{i}.txt"):
                    break
                with open(f"{save_dir}/_error_log_{i}.txt", "r") as f_sub:
                    f.write(f_sub.read())

            log = get_summary_log(summary)
            f.write(log)

        print(log.strip())

        write_run_summary(save_dir)
        


if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    add_path_to_dust3r(args.weights)
    from dust3r.utils.image import load_images_for_eval as load_images
    from dust3r.utils.image import load_masks_for_eval as load_masks
    from dust3r.post_process import estimate_focal_knowing_depth
    from dust3r.model import ARCroco3DStereo
    from dust3r.utils.camera import pose_encoding_to_camera
    from dust3r.utils.geometry import to_euclidean_dist
    from dust3r.smpl_model import SMPLModel
    from dust3r.utils.image import unpad_image
    from post_optimization import build_smpl_layer

    args.no_crop = False

    def _crop_resize(image, intrinsics, crop_res):
        import dust3r.datasets.utils.cropping as cropping
        from dust3r.utils.image import ImgNorm
        
        # image is a tensor in CHW with values in [-1, 1]; convert to HWC uint8 for PIL
        img_device = image.device if isinstance(image, torch.Tensor) else None
        had_batch_dim = False
        if isinstance(image, torch.Tensor):
            # accept [3,H,W] or [1,3,H,W]; squeeze batch if present
            if image.dim() == 4:
                assert image.shape[0] == 1, "_crop_resize expects a single image; got a batch"
                image = image.squeeze(0)
                had_batch_dim = True
            elif image.dim() != 3:
                raise RuntimeError(f"Unexpected image tensor shape {tuple(image.shape)}; expected CHW or 1xCHW")

            image_np = (
                (image.detach().cpu().permute(1, 2, 0).numpy() * 0.5 +0.5) * 255
            ).clip(0, 255).astype(np.uint8)
        else:
            image_np = image

        target_resolution = np.array(crop_res)
        image_pil, _, intrinsics = cropping.rescale_image_depthmap(
            image_np, None, intrinsics, target_resolution
        )

        # actual cropping (if necessary) with bilinear interpolation
        intrinsics2 = cropping.camera_matrix_of_crop(
            intrinsics, image_pil.size, crop_res, offset_factor=0.5
        )
        crop_bbox = cropping.bbox_from_intrinsics_in_out(
            intrinsics, intrinsics2, crop_res
        )
        image_pil, _, intrinsics2 = cropping.crop_image_depthmap(
            image_pil, None, intrinsics, crop_bbox
        )

        # convert back to normalized CHW tensor on original device
        image_arr = np.array(image_pil)
        if image_arr.ndim == 2:
            image_arr = np.repeat(image_arr[..., None], 3, axis=2)
        image_tensor = ImgNorm(image_pil)  # CHW, [-1, 1]
        if had_batch_dim:
            image_tensor = image_tensor.unsqueeze(0)
        if img_device is not None:
            image_tensor = image_tensor.to(img_device)

        # return intrinsics as torch tensor with batch dim like upstream expects
        intrinsics_tensor = torch.from_numpy(intrinsics2).unsqueeze(0)

        return image_tensor, intrinsics_tensor

    class EvalFrameDataset(torch.utils.data.Dataset):
        """Lazily produces one view dict per frame for the eval streaming pipeline.

        Mirrors the no-raymap branch of the previous prepare_input (above), but
        loads one frame at a time via load_images on a single-element list and
        drops the [1, 6, H, W] NaN ray_map placeholder, which is unused on the
        lighter inference path (forward_step / _recurrent_rollout never read it).
        """

        def __init__(
            self, img_paths, msk_paths, size, crop, load_func, annots,
            sampled_indices, reset_interval, crop_res,
        ):
            self.img_paths = list(img_paths)
            self.msk_paths = list(msk_paths) if msk_paths else []
            self.size = size
            self.crop = crop
            self.load_func = load_func
            self.annots = annots
            self.sampled_indices = list(sampled_indices)
            self.reset_interval = reset_interval
            self.crop_res = crop_res

        def __len__(self):
            return len(self.img_paths)

        def __getitem__(self, i):
            images = load_images(
                [self.img_paths[i]], size=self.size, verbose=False, crop=self.crop,
            )
            images = self.load_func(
                ([self.img_paths[i]], images, self.annots, [self.sampled_indices[i]]),
            )
            image = images[0]

            view = {
                "img": image["img"],
                "true_shape": torch.from_numpy(image["true_shape"]),
                "idx": i,
                "instance": str(i),
                "camera_pose": torch.from_numpy(image["camera_pose"]).unsqueeze(0),
                "camera_intrinsics": torch.from_numpy(image["intrinsics"]).unsqueeze(0),
                "img_mask": torch.tensor(True).unsqueeze(0),
                "ray_mask": torch.tensor(False).unsqueeze(0),
                "update": torch.tensor(True).unsqueeze(0),
                "reset": torch.tensor((i + 1) % self.reset_interval == 0).unsqueeze(0),
            }

            if self.crop_res is not None:
                view["img"], view["camera_intrinsics"] = _crop_resize(
                    image["img"], image["intrinsics"], self.crop_res,
                )
                view["true_shape"] = torch.tensor(
                    [view["img"].shape[-2:]], dtype=torch.int32,
                )

            if self.msk_paths:
                msks = load_masks(
                    [self.msk_paths[i]], size=self.size, verbose=False, crop=self.crop,
                )
                view["msk"] = msks[0]

            for key in image.keys():
                if key.startswith(("smpl", "T_w2c")):
                    view[key] = torch.tensor(image[key]).unsqueeze(0)

            return view

    model = ARCroco3DStereo.from_pretrained(args.weights)
    # SMPL model for gt
    smpl_model = SMPLModel(
        "cpu", 
        model_args={
            'patch_size': model.croco_args['patch_size'], 
            'mhmr_img_res': model.mhmr_img_res, 
            'bb_patch_size': model.bb_patch_size
        },
        eval_args={
            'dataset': args.eval_dataset,
            'use_fake_K': args.use_fake_K
        }
    )
    # Resolve VSMPL device once so the processor and the attach call agree.
    args.vsmpl_device = args.vsmpl_device or args.device

    # SMPL layer for pred. VolumetricSMPL is needed when:
    #   - --optimize     -> the joint hh + selfpen optimizer needs volume.query
    #   - --eval_hh_sdf  -> the SDF-based human-human metric needs volume.query
    # The eval pipeline's SMPL forward (get_pred_smpl) consumes CPU tensors,
    # so build on CPU; optimize_frame_inplace temporarily moves the whole
    # layer (body + volume) to vsmpl_device for the Adam loop and restores
    # it to CPU before returning.
    needs_vol = args.optimize or args.eval_hh_sdf
    smpl_layer = build_smpl_layer(num_betas=10, device="cpu", attach_vol=needs_vol)

    eval_smpl_error(args, model, smpl_model, smpl_layer, save_dir=args.output_dir)
