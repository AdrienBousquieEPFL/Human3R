from copy import deepcopy
import cv2

import os
import re
import numpy as np
import torch
import roma
import math
import tqdm
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.spatial.transform import Rotation
from eval.relpose.evo_utils import *
from PIL import Image
import imageio.v2 as iio
from matplotlib.figure import Figure
from itertools import product

def todevice(batch, device, callback=None, non_blocking=False):
    """Transfer some variables to another device (i.e. GPU, CPU:torch, CPU:numpy).

    batch: list, tuple, dict of tensors or other things
    device: pytorch device or 'numpy'
    callback: function that would be called on every sub-elements.
    """
    if callback:
        batch = callback(batch)

    if isinstance(batch, dict):
        return {k: todevice(v, device) for k, v in batch.items()}

    if isinstance(batch, (tuple, list)):
        return type(batch)(todevice(x, device) for x in batch)

    x = batch
    if device == "numpy":
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
    elif x is not None:
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if torch.is_tensor(x):
            x = x.to(device, non_blocking=non_blocking)
    return x


to_device = todevice  # alias


def to_numpy(x):
    return todevice(x, "numpy")


def compute_prf1(count, miss, fp):
    """
    Code modified from https://github.com/Arthur151/ROMP/blob/4eebd3647f57d291d26423e51f0d514ff7197cb3/simple_romp/evaluation/RH_evaluation/evaluation.py#L90
    """
    if count == 0:
        return 0, 0, 0
    all_tp = count - miss
    all_fp = fp
    all_fn = miss
    if all_tp == 0:
        return 0., 0., 0.
    all_f1_score = round(all_tp / (all_tp + 0.5 * (all_fp + all_fn)), 2)
    all_recall = round(all_tp / (all_tp + all_fn), 2)
    all_precision = round(all_tp / (all_tp + all_fp), 2)
    return 100. * all_precision, 100.* all_recall, 100. * all_f1_score


def match_2d_greedy(
        pred_kps,
        gtkp,
        valid_mask,
        imgPath=None,
        baseline=None,
        iou_thresh=0.05,
        valid=None,
        ind=-1):
    '''
    Code modified from: https://github.com/Arthur151/ROMP/blob/4eebd3647f57d291d26423e51f0d514ff7197cb3/simple_romp/trace2/evaluation/eval_3DPW.py#L232
    matches groundtruth keypoints to the detection by considering all possible matchings.
    :return: best possible matching, a list of tuples, where each tuple corresponds to one match of pred_person.to gt_person.
            the order within one tuple is as follows (idx_pred_kps, idx_gt_kps)
    '''
    predList = np.arange(len(pred_kps))
    gtList = np.arange(len(gtkp))
    # get all pairs of elements in pred_kps, gtkp
    # all combinations of 2 elements from l1 and l2
    combs = list(product(predList, gtList))

    errors_per_pair = {}
    errors_per_pair_list = []
    for comb in combs:
        vmask = valid_mask[comb[1]]
        assert vmask.sum()>0, print('no valid points')
        errors_per_pair[str(comb)] = np.linalg.norm(pred_kps[comb[0]][vmask, :2] - gtkp[comb[1]][vmask, :2], 2)
        errors_per_pair_list.append(errors_per_pair[str(comb)])

    gtAssigned = np.zeros((len(gtkp),), dtype=bool)
    opAssigned = np.zeros((len(pred_kps),), dtype=bool)
    errors_per_pair_list = np.array(errors_per_pair_list)

    bestMatch = []
    excludedGtBecauseInvalid = []
    falsePositiveCounter = 0
    while np.sum(gtAssigned) < len(gtAssigned) and np.sum(
            opAssigned) + falsePositiveCounter < len(pred_kps):
        found = False
        falsePositive = False
        while not(found):
            if sum(np.inf == errors_per_pair_list) == len(
                    errors_per_pair_list):
                print('something went wrong here')

            minIdx = np.argmin(errors_per_pair_list)
            minComb = combs[minIdx]
            # compute IOU
            iou = get_bbx_overlap(
                pred_kps[minComb[0]], gtkp[minComb[1]]) #, imgPath, baseline)
            # if neither prediction nor ground truth has been matched before and iou
            # is larger than threshold
            if not(opAssigned[minComb[0]]) and not(
                    gtAssigned[minComb[1]]) and iou >= iou_thresh:
                #print(imgPath + ': found matching')
                found = True
                errors_per_pair_list[minIdx] = np.inf
            else:
                errors_per_pair_list[minIdx] = np.inf
                # if errors_per_pair_list[minIdx] >
                # matching_threshold*headBboxs[combs[minIdx][1]]:
                if iou < iou_thresh:
                    #print(
                    #   imgPath + ': false positive detected using threshold')
                    found = True
                    falsePositive = True
                    falsePositiveCounter += 1

        # if ground truth of combination is valid keep the match, else exclude
        # gt from matching
        if not(valid is None):
            if valid[minComb[1]]:
                if not falsePositive:
                    bestMatch.append(minComb)
                    opAssigned[minComb[0]] = True
                    gtAssigned[minComb[1]] = True
            else:
                gtAssigned[minComb[1]] = True
                excludedGtBecauseInvalid.append(minComb[1])

        elif not falsePositive:
            # same as above but without checking for valid
            bestMatch.append(minComb)
            opAssigned[minComb[0]] = True
            gtAssigned[minComb[1]] = True

    bestMatch = np.array(bestMatch)
    # add false positives and false negatives to the matching
    # find which elements have been successfully assigned
    opAssigned = []
    gtAssigned = []
    for pair in bestMatch:
        opAssigned.append(pair[0])
        gtAssigned.append(pair[1])
    opAssigned.sort()
    gtAssigned.sort()

    falsePositives = []
    misses = []

    # handle false positives
    opIds = np.arange(len(pred_kps))
    # returns values of oIds that are not in opAssigned
    notAssignedIds = np.setdiff1d(opIds, opAssigned)
    for notAssignedId in notAssignedIds:
        falsePositives.append(notAssignedId)
    gtIds = np.arange(len(gtList))
    # returns values of gtIds that are not in gtAssigned
    notAssignedIdsGt = np.setdiff1d(gtIds, gtAssigned)

    # handle false negatives/misses
    for notAssignedIdGt in notAssignedIdsGt:
        if not(valid is None):  # if using the new matching
            if valid[notAssignedIdGt]:
                #print(imgPath + ': miss')
                misses.append(notAssignedIdGt)
            else:
                excludedGtBecauseInvalid.append(notAssignedIdGt)
        else:
            #print(imgPath + ': miss')
            misses.append(notAssignedIdGt)

    return bestMatch, falsePositives, misses  # tuples are (idx_pred_kps, idx_gt_kps)

def get_bbx_overlap(p1, p2):
    """
    Code modifed from https://github.com/Arthur151/ROMP/blob/4eebd3647f57d291d26423e51f0d514ff7197cb3/simple_romp/trace2/evaluation/eval_3DPW.py#L185
    """
    min_p1 = np.min(p1, axis=0)
    min_p2 = np.min(p2, axis=0)
    max_p1 = np.max(p1, axis=0)
    max_p2 = np.max(p2, axis=0)

    bb1 = {}
    bb2 = {}

    bb1['x1'] = min_p1[0]
    bb1['x2'] = max_p1[0]
    bb1['y1'] = min_p1[1]
    bb1['y2'] = max_p1[1]
    bb2['x1'] = min_p2[0]
    bb2['x2'] = max_p2[0]
    bb2['y1'] = min_p2[1]
    bb2['y2'] = max_p2[1]

    assert bb1['x1'] < bb1['x2']
    assert bb1['y1'] < bb1['y2']
    assert bb2['x1'] < bb2['x2']
    assert bb2['y1'] < bb2['y2']
    # determine the coordinates of the intersection rectangle
    x_left = max(bb1['x1'], bb2['x1'])
    y_top = max(bb1['y1'], bb2['y1'])
    x_right = min(bb1['x2'], bb2['x2'])
    y_bottom = min(bb1['y2'], bb2['y2'])

    # The intersection of two axis-aligned bounding boxes is always an
    # axis-aligned bounding box
    intersection_area = max(0, x_right - x_left + 1) * \
        max(0, y_bottom - y_top + 1)

    # compute the area of both AABBs
    bb1_area = (bb1['x2'] - bb1['x1'] + 1) * (bb1['y2'] - bb1['y1'] + 1)
    bb2_area = (bb2['x2'] - bb2['x1'] + 1) * (bb2['y2'] - bb2['y1'] + 1)

    # compute the intersection over union by taking the intersection
    # area and dividing it by the sum of prediction + ground-truth
    # areas - the interesection area
    iou = intersection_area / float(bb1_area + bb2_area - intersection_area)

    return iou

    
def avg_per_human(lst, default=0.0):
    values = [x for arr in lst for x in np.array(arr).flatten()]
    return np.mean(values) if values else default


_NA = "N/A"


def _fmt(value):
    """Format a metric value as a float string, or N/A if missing/empty."""
    if value is None:
        return _NA
    if isinstance(value, (list, tuple)) and not value:
        return _NA
    if isinstance(value, float):
        return f"{value:.1f}"
    return f"{float(value):.1f}"


def _fmt_per_human(metrics, key):
    """Format a per-human metric, returning N/A when the key is absent."""
    if key not in metrics or not metrics[key]:
        return _NA
    return f"{avg_per_human(metrics[key]):.1f}"


def _fmt_per_human_pct(metrics, key):
    """Format a per-human fraction in [0,1] as a percentage (×100)."""
    if key not in metrics or not metrics[key]:
        return _NA
    return f"{100.0 * avg_per_human(metrics[key]):.1f}"


def _fmt_per_human_prec(metrics, key, nd=6):
    """Per-human metric at higher precision. Small raw fractions like the SDF
    intersection ratio (~1e-3) lose all signal at the default .1f, so the
    error-log keeps them raw with enough decimals to survive the round-trip
    through extract_metrics -> calculate_averages -> get_summary_log/fmt_pct."""
    if key not in metrics or not metrics[key]:
        return _NA
    return f"{avg_per_human(metrics[key]):.{nd}f}"

_METRIC_NAMES = [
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


def _empty_summary():
    return (0, {name: None for name in _METRIC_NAMES})


def extract_metrics(file_path):
    with open(file_path, "r") as file:
        content = file.read()

    num = r"([\d.]+|N/A)"
    pattern = (
        r"n_human: (\d+).*?"
        f"PVE: {num}, PA-PVE: {num}, Metric-PVE: {num}, "
        f"MPJPE: {num}, PA-MPJPE: {num}, Metric-MPJPE: {num}, RootError: {num}, "
        f"W-MPJPE: {num}, WA-MPJPE: {num}, RTE: {num}, Scaled-RTE: {num}, "
        f"Jitter: {num}, Foot-Sliding: {num}, "
        f"SP-NColl: {num}, SP-BufPct: {num}, SP-NFaces: {num}, SP-FacesPct: {num}, "
        f"IP-NColl: {num}, IP-BufPct: {num}, IP-NFaces: {num}, IP-FacesPct: {num}, "
        f"Precision: {num}, Recall: {num}, F1-Score: {num}, "
        f"HH-SDF-Depth: {num}, HH-SDF-Ratio: {num}"
    )
    matches = re.findall(pattern, content)

    if not matches:
        return _empty_summary()

    total_humans = 0
    weighted_sums = {name: 0.0 for name in _METRIC_NAMES}
    metric_humans = {name: 0 for name in _METRIC_NAMES}

    for match in matches:
        n_human = int(match[0])
        total_humans += n_human
        for name, raw in zip(_METRIC_NAMES, match[1:]):
            if raw == _NA:
                continue
            weighted_sums[name] += float(raw) * n_human
            metric_humans[name] += n_human

    if total_humans == 0:
        return _empty_summary()

    averages = {
        name: (weighted_sums[name] / metric_humans[name]
               if metric_humans[name] > 0 else None)
        for name in _METRIC_NAMES
    }

    return total_humans, averages


def process_directory(directory):
    results = []
    for root, _, files in os.walk(directory):
        for file in sorted(files):
            if file.endswith(".txt"):
                file_path = os.path.join(root, file)
                result = extract_metrics(file_path)
                if result[0] > 0:
                    results.append(result)
    return results


def calculate_averages(results):
    if not results:
        return _empty_summary()

    total_humans = sum(r[0] for r in results)
    if total_humans == 0:
        return _empty_summary()

    weighted_sums = {name: 0.0 for name in _METRIC_NAMES}
    metric_humans = {name: 0 for name in _METRIC_NAMES}
    for n_human, metrics in results:
        for name in _METRIC_NAMES:
            v = metrics.get(name)
            if v is None:
                continue
            weighted_sums[name] += v * n_human
            metric_humans[name] += n_human

    averages = {
        name: (weighted_sums[name] / metric_humans[name]
               if metric_humans[name] > 0 else None)
        for name in _METRIC_NAMES
    }

    return total_humans, averages

def visualize(
    save_dir, img_path, view, gt_v3d_c, pred_v3d_c, 
    K_to_proj, gt_K, bestMatch, smpl_face
):
    from dust3r.utils import render_meshes, denormalize_rgb
    from viser_utils import get_color
    from PIL import Image
    
    os.makedirs(save_dir, exist_ok=True)
    n_humans_i = pred_v3d_c.shape[0]

    # image
    img_array = denormalize_rgb(view.cpu().numpy())

    focal = K_to_proj[[0,1],[0,1]].cpu().numpy()
    princpt = K_to_proj[[0,1],[-1,-1]].cpu().numpy()
    gt_focal = gt_K[[0,1],[0,1]].cpu().numpy()
    gt_princpt = gt_K[[0,1],[-1,-1]].cpu().numpy()

    gt_color_indices = list(range(gt_v3d_c.shape[0]))
    pred_color_indices = [-1] * n_humans_i
    for (pid, gid) in bestMatch:
        pred_color_indices[pid] = gt_color_indices[gid]

    next_color_idx = max(gt_color_indices) + 1 if gt_color_indices else 0
    for i in range(len(pred_color_indices)):
        if pred_color_indices[i] == -1:
            pred_color_indices[i] = next_color_idx
            next_color_idx += 1

    # gt
    gt_verts, gt_faces = [], []
    for j in range(gt_v3d_c.shape[0]):
        gt_verts.append(gt_v3d_c[j].cpu().numpy().reshape(-1,3))
        gt_faces.append(smpl_face)

    gt_colors = [get_color(gt_color_indices[j])/255 for j in range(len(gt_verts))]
    gt_rend_array = render_meshes(img_array.copy(), 
                                    gt_verts, 
                                    gt_faces,
                                    {'focal': gt_focal, 'princpt': gt_princpt},
                                    color=gt_colors)
    
    # pred
    pred_verts, pred_faces = [], []
    for j in range(n_humans_i):
        pred_verts.append(pred_v3d_c[j].cpu().numpy().reshape(-1,3))
        pred_faces.append(smpl_face)
    
    pred_colors = [get_color(pred_color_indices[j])/255 for j in range(len(pred_verts))]
    pred_rend_array = render_meshes(img_array.copy(), 
                                    pred_verts, 
                                    pred_faces,
                                    {'focal': focal, 'princpt': princpt},
                                    color=pred_colors)

    img = np.concatenate([img_array, pred_rend_array, gt_rend_array], 1)
    Image.fromarray(img).save(
        os.path.join(
            f"{save_dir}/{os.path.splitext(os.path.basename(img_path))[0]}.jpg"
            ))

def write_log(log_path, dataset, seq, counter, metrics):
    with open(log_path, "a") as f:
        f.write(
            f"{dataset}-{seq: <16} |  "
            f"n_human: {counter['n_human']:06d} | "
            f"PVE: {_fmt_per_human(metrics, 'ca_pve')}, "
            f"PA-PVE: {_fmt_per_human(metrics, 'pa_pve')}, "
            f"Metric-PVE: {_fmt_per_human(metrics, 'me_pve')}, "
            f"MPJPE: {_fmt_per_human(metrics, 'ca_mpjpe')}, "
            f"PA-MPJPE: {_fmt_per_human(metrics, 'pa_mpjpe')}, "
            f"Metric-MPJPE: {_fmt_per_human(metrics, 'me_mpjpe')}, "
            f"RootError: {_fmt_per_human(metrics, 'rt_error')}, "
            f"W-MPJPE: {_fmt_per_human(metrics, 'wa2_mpjpe')}, "
            f"WA-MPJPE: {_fmt_per_human(metrics, 'waa_mpjpe')}, "
            f"RTE: {_fmt_per_human(metrics, 'rte')}, "
            f"Scaled-RTE: {_fmt_per_human(metrics, 'rte_scaled')}, "
            f"Jitter: {_fmt_per_human(metrics, 'jitter')}, "
            f"Foot-Sliding: {_fmt_per_human(metrics, 'fs')}, "
            f"SP-NColl: {_fmt_per_human(metrics, 'sp_n_collisions')}, "
            f"SP-BufPct: {_fmt_per_human_pct(metrics, 'sp_frac_buffer_filled')}, "
            f"SP-NFaces: {_fmt_per_human(metrics, 'sp_n_faces_colliding')}, "
            f"SP-FacesPct: {_fmt_per_human_pct(metrics, 'sp_frac_faces_colliding')}, "
            f"IP-NColl: {_fmt_per_human(metrics, 'ip_n_collisions')}, "
            f"IP-BufPct: {_fmt_per_human_pct(metrics, 'ip_frac_buffer_filled')}, "
            f"IP-NFaces: {_fmt_per_human(metrics, 'ip_n_faces_colliding')}, "
            f"IP-FacesPct: {_fmt_per_human_pct(metrics, 'ip_frac_faces_colliding')}, "
            f"Precision: {_fmt(metrics.get('precision'))}, "
            f"Recall: {_fmt(metrics.get('recall'))}, "
            f"F1-Score: {_fmt(metrics.get('f1_score'))}, "
            f"HH-SDF-Depth: {_fmt_per_human_prec(metrics, 'hh_sdf_total_depth_mm')}, "
            f"HH-SDF-Ratio: {_fmt_per_human_prec(metrics, 'hh_sdf_intersection_ratio')}\n"
        )

def get_summary_log(summary):
    """Generate summary log for evaluation results.

    Expects ``summary`` as the (total_humans, metrics_dict) tuple produced
    by ``calculate_averages``. Missing metrics (e.g. GT-dependent metrics on
    video-only sequences) are printed as ``N/A``.
    """
    total_humans, metrics = summary

    def fmt(name):
        v = metrics.get(name)
        return f"{v:6.1f}" if v is not None else f"{_NA:>6}"

    def fmt_pct(name):
        """Format a fraction (0..1) as a percentage with 3 decimals."""
        v = metrics.get(name)
        return f"{v * 100:6.3f}" if v is not None else f"{_NA:>6}"

    def fmt4(name):
        """4-decimal mm for small mean-based depths (hh_sdf ~0.0X mm)."""
        v = metrics.get(name)
        return f"{v:8.4f}" if v is not None else f"{_NA:>8}"

    return (
        f"EVALUATION SUMMARY\n"
        f"{'='*7}EVALUATION SUMMARY{'='*7}\n"
        f"Total Humans: {total_humans}\n"
        f"\n"
        f"Camera Coordinate Metrics (mm):\n"
        f"  PVE:         {fmt('ca_pve')}\n"
        f"  PA-PVE:      {fmt('pa_pve')}\n"
        f"  Metric-PVE:  {fmt('me_pve')}\n"
        f"\n"
        f"  MPJPE:       {fmt('ca_mpjpe')}\n"
        f"  PA-MPJPE:    {fmt('pa_mpjpe')}\n"
        f"  Metric-MPJPE: {fmt('me_mpjpe')}\n"
        f"  Root-Error:  {fmt('rt_error')}\n"
        f"\n"
        f"Global Coordinate Metrics (cm):\n"
        f"  W-MPJPE:     {fmt('wa2_mpjpe')}\n"
        f"  WA-MPJPE:    {fmt('waa_mpjpe')}\n"
        f"  RTE:         {fmt('rte')}\n"
        f"  Scaled-RTE:  {fmt('rte_scaled')}\n"
        f"  Jitter:      {fmt('jitter')}\n"
        f"  Foot-Sliding: {fmt('fs')}\n"
        f"\n"
        f"Self-Penetration Metrics (per human):\n"
        f"  N-Collisions:     {fmt('sp_n_collisions')}\n"
        f"  Buffer-Used (%):  {fmt('sp_frac_buffer_filled')}\n"
        f"  N-Faces-Coll:     {fmt('sp_n_faces_colliding')}\n"
        f"  Faces-Coll (%):   {fmt('sp_frac_faces_colliding')}\n"
        f"\n"
        f"Human-Human Penetration Metrics (per pair):\n"
        f"  N-Collisions:     {fmt('ip_n_collisions')}\n"
        f"  Buffer-Used (%):  {fmt('ip_frac_buffer_filled')}\n"
        f"  N-Faces-Coll:     {fmt('ip_n_faces_colliding')}\n"
        f"  Faces-Coll (%):   {fmt('ip_frac_faces_colliding')}\n"
        f"\n"
        f"Human-Human SDF Penetration (per frame, VolumetricSMPL):\n"
        f"  Total Depth (mm):     {fmt4('hh_sdf_total_depth_mm')}\n"
        f"  Intersection Ratio %: {fmt_pct('hh_sdf_intersection_ratio')}\n"
        f"\n"
        f"Detection Metrics (%):\n"
        f"  Precision:   {fmt('precision')}\n"
        f"  Recall:      {fmt('recall')}\n"
        f"  F1-Score:    {fmt('f1_score')}\n"
        f"{'='*32}\n"
    )
    

# Evaluation metrics
# Code modifed from https://github.com/zju3dv/GVHMR/blob/088caff492aa38c2d82cea363b78a3c65a83118f/hmr4d/utils/eval/eval_utils.py

def compute_jpe(S1, S2):
    return torch.sqrt(((S1 - S2) ** 2).sum(dim=-1)).mean(dim=-1).numpy()

def compute_perjoint_jpe(S1, S2):
    return torch.sqrt(((S1 - S2) ** 2).sum(dim=-1)).numpy()

def batch_compute_similarity_transform_torch(S1, S2):
    '''
    Computes a similarity transform (sR, t) that takes
    a set of 3D points S1 (3 x N) closest to a set of 3D points S2,
    where R is an 3x3 rotation matrix, t 3x1 translation, s scale.
    i.e. solves the orthogonal Procrutes problem.
    '''
    S1 = S1.permute(0,2,1)
    S2 = S2.permute(0,2,1)
    transposed = True

    # 1. Remove mean.
    mu1 = S1.mean(axis=-1, keepdims=True)
    mu2 = S2.mean(axis=-1, keepdims=True)

    X1 = S1 - mu1
    X2 = S2 - mu2

    # 2. Compute variance of X1 used for scale.
    var1 = torch.sum(X1**2, dim=1).sum(dim=1)

    # 3. The outer product of X1 and X2.
    K = X1.bmm(X2.permute(0,2,1))

    # 4. Solution that Maximizes trace(R'K) is R=U*V', where U, V are
    # singular vectors of K.
    U, s, V = torch.svd(K)

    # Construct Z that fixes the orientation of R to get det(R)=1.
    Z = torch.eye(U.shape[1], device=S1.device).unsqueeze(0)
    Z = Z.repeat(U.shape[0],1,1)
    Z[:,-1, -1] *= torch.sign(torch.det(U.bmm(V.permute(0,2,1))))

    # Construct R.
    R = V.bmm(Z.bmm(U.permute(0,2,1)))

    # 5. Recover scale.
    scale = torch.cat([torch.trace(x).unsqueeze(0) for x in R.bmm(K)]) / var1

    # 6. Recover translation.
    t = mu2 - (scale.unsqueeze(-1).unsqueeze(-1) * (R.bmm(mu1)))

    # 7. Error:
    S1_hat = scale.unsqueeze(-1).unsqueeze(-1) * R.bmm(S1) + t

    if transposed:
        S1_hat = S1_hat.permute(0,2,1)

    return S1_hat

def batch_align_by_pelvis(data_list, pelvis_idxs):
    """
    Assumes data is given as [pred_j3d, target_j3d, pred_verts, target_verts].
    Each data is in shape of (batch, num_points, 3)
    Pelvis is notated as one / two joints indices.
    Align all data to the corresponding pelvis location.
    """

    pred_j3d, target_j3d, pred_verts, target_verts = data_list
    
    pred_pelvis = pred_j3d[:, pelvis_idxs].mean(dim=1, keepdims=True).clone()
    target_pelvis = target_j3d[:, pelvis_idxs].mean(dim=1, keepdims=True).clone()
    
    # Align to the pelvis
    pred_j3d = pred_j3d - pred_pelvis
    target_j3d = target_j3d - target_pelvis
    pred_verts = pred_verts - pred_pelvis
    target_verts = target_verts - target_pelvis
    
    return (pred_j3d, target_j3d, pred_verts, target_verts, pred_pelvis, target_pelvis)

def align_pcl(Y, X, weight=None, fixed_scale=False):
    """
    align similarity transform to align X with Y using umeyama method
    X' = s * R * X + t is aligned with Y
    :param Y (*, N, 3) first trajectory
    :param X (*, N, 3) second trajectory
    :param weight (*, N, 1) optional weight of valid correspondences
    :returns s (*, 1), R (*, 3, 3), t (*, 3)
    """
    *dims, N, _ = Y.shape
    N = torch.ones(*dims, 1, 1) * N

    if weight is not None:
        Y = Y * weight
        X = X * weight
        N = weight.sum(dim=-2, keepdim=True)  # (*, 1, 1)

    # subtract mean
    my = Y.sum(dim=-2) / N[..., 0]  # (*, 3)
    mx = X.sum(dim=-2) / N[..., 0]
    y0 = Y - my[..., None, :]  # (*, N, 3)
    x0 = X - mx[..., None, :]

    if weight is not None:
        y0 = y0 * weight
        x0 = x0 * weight

    # correlation
    C = torch.matmul(y0.transpose(-1, -2), x0) / N  # (*, 3, 3)
    U, D, Vh = torch.linalg.svd(C)  # (*, 3, 3), (*, 3), (*, 3, 3)

    S = torch.eye(3).reshape(*(1,) * (len(dims)), 3, 3).repeat(*dims, 1, 1)
    neg = torch.det(U) * torch.det(Vh.transpose(-1, -2)) < 0
    S[neg, 2, 2] = -1

    R = torch.matmul(U, torch.matmul(S, Vh))  # (*, 3, 3)

    D = torch.diag_embed(D)  # (*, 3, 3)
    if fixed_scale:
        s = torch.ones(*dims, 1, device=Y.device, dtype=torch.float32)
    else:
        var = torch.sum(torch.square(x0), dim=(-1, -2), keepdim=True) / N  # (*, 1, 1)
        s = torch.diagonal(torch.matmul(D, S), dim1=-2, dim2=-1).sum(dim=-1, keepdim=True) / var[..., 0]  # (*, 1)

    t = my - s * torch.matmul(R, mx[..., None])[..., 0]  # (*, 3)

    return s, R, t

def global_align_joints(gt_joints, pred_joints):
    """
    :param gt_joints (T, J, 3)
    :param pred_joints (T, J, 3)
    """
    s_glob, R_glob, t_glob = align_pcl(gt_joints.reshape(-1, 3), pred_joints.reshape(-1, 3))
    pred_glob = s_glob * torch.einsum("ij,tnj->tni", R_glob, pred_joints) + t_glob[None, None]
    return pred_glob

def first_align_joints(gt_joints, pred_joints):
    """
    align the first two frames
    :param gt_joints (T, J, 3)
    :param pred_joints (T, J, 3)
    """
    # (1, 1), (1, 3, 3), (1, 3)
    s_first, R_first, t_first = align_pcl(gt_joints[:2].reshape(1, -1, 3), pred_joints[:2].reshape(1, -1, 3))
    pred_first = s_first * torch.einsum("tij,tnj->tni", R_first, pred_joints) + t_first[:, None]
    return pred_first

def compute_rte(target_trans, pred_trans, fixed_scale=True):
    # Compute the global alignment
    scale, rot, trans = align_pcl(target_trans[None, :], pred_trans[None, :], fixed_scale=fixed_scale)
    pred_trans_hat = (scale * torch.einsum("tij,tnj->tni", rot, pred_trans[None, :]) + trans[None, :])[0]

    # Compute the entire displacement of ground truth trajectory
    disps, disp = [], 0
    for p1, p2 in zip(target_trans, target_trans[1:]):
        delta = (p2 - p1).norm(2, dim=-1)
        disp += delta
        disps.append(disp)

    # Compute absolute root-translation-error (RTE)
    rte = torch.norm(target_trans - pred_trans_hat, 2, dim=-1)

    # Normalize it to the displacement
    return (rte / disp).numpy()


def compute_jitter(joints, fps=30):
    """compute jitter of the motion
    Args:
        joints (N, J, 3).
        fps (float).
    Returns:
        jitter (N-3).
    """
    pred_jitter = torch.norm(
        (joints[3:] - 3 * joints[2:-1] + 3 * joints[1:-2] - joints[:-3]) * (fps**3),
        dim=2,
    ).mean(dim=-1)

    return pred_jitter.cpu().numpy() / 10.0

def compute_self_penetration(verts, faces, return_face_indices=False):
    """Detect self-intersecting triangles for each human's SMPL mesh.

    Args:
        verts: (N, V, 3) tensor — vertex positions for N humans
        faces: (F, 3) int tensor — triangle indices into verts (SMPL topology)
        return_face_indices: when True, also return a list of length N where
            each entry is a set of face indices involved in any self-pen
            pair for that human. Used by compute_hh_inter_penetration to
            exclude already-self-penetrating faces from the inter-pen tally.

    Returns:
        dict with four (N,) float numpy arrays:
            sp_n_collisions:         raw collision-pair count per human
            sp_frac_buffer_filled:    fraction of the BVH max_collisions buffer used
            sp_n_faces_colliding:    number of distinct faces involved in a collision
            sp_frac_faces_colliding:  fraction of total SMPL faces involved
        For N == 0, returns arrays of length 0.
        When return_face_indices is True, returns (dict, list[set[int]]).
    """
    empty = {
        "sp_n_collisions": np.zeros((0,), dtype=np.float32),
        "sp_frac_buffer_filled": np.zeros((0,), dtype=np.float32),
        "sp_n_faces_colliding": np.zeros((0,), dtype=np.float32),
        "sp_frac_faces_colliding": np.zeros((0,), dtype=np.float32),
    }
    if verts.shape[0] == 0:
        if return_face_indices:
            return empty, []
        return empty

    from mesh_intersection.bvh_search_tree import BVH

    triangles = verts[:, faces].cuda()
    bvh_model = BVH(max_collisions=8)
    collisions = bvh_model(triangles)
    valid = collisions[..., 0] >= 0  # (N, max_collisions)

    n_collisions_per_human = valid.sum(dim=1).float()
    max_possible_collisions = collisions.shape[1]
    pct_buffer_filled_per_human = n_collisions_per_human / max_possible_collisions

    n_total_faces = faces.shape[0]
    n_unique_faces_per_human = torch.zeros_like(n_collisions_per_human)
    self_pen_faces_per_human = [] if return_face_indices else None
    for h in range(collisions.shape[0]):
        pairs = collisions[h][valid[h]]
        flat = pairs.flatten()
        n_unique_faces_per_human[h] = torch.unique(flat).numel()
        if return_face_indices:
            self_pen_faces_per_human.append(
                set(flat.cpu().tolist()) if flat.numel() > 0 else set()
            )
    pct_faces_colliding_per_human = n_unique_faces_per_human / n_total_faces

    result = {
        "sp_n_collisions": n_collisions_per_human.detach().cpu().numpy(),
        "sp_frac_buffer_filled": pct_buffer_filled_per_human.detach().cpu().numpy(),
        "sp_n_faces_colliding": n_unique_faces_per_human.detach().cpu().numpy(),
        "sp_frac_faces_colliding": pct_faces_colliding_per_human.detach().cpu().numpy(),
    }
    if return_face_indices:
        return result, self_pen_faces_per_human
    return result


def compute_hh_inter_penetration(verts, faces, self_pen_faces_per_human,
                                 max_collisions=8):
    """Per-pair human-human inter-penetration via batched BVH.

    For each (i, j) human pair (P = C(N, 2) pairs total), builds a
    combined triangle batch of shape (P, 2F, 3, 3) where within each
    batch slot indices [0, F) belong to human i and [F, 2F) to human j.
    Runs BVH once, keeps only cross-region collisions, and excludes any
    pair where the face is already self-penetrating in its human (the
    face-index sets from compute_self_penetration with
    return_face_indices=True).

    Args:
        verts: (N, V, 3) — vertex positions for N humans
        faces: (F, 3)   — SMPL triangle indices
        self_pen_faces_per_human: list of length N, each a set of face
            indices involved in self-pen for that human
        max_collisions: BVH buffer size

    Returns:
        dict with four (P,) float32 numpy arrays:
            ip_n_collisions, ip_frac_buffer_filled,
            ip_n_faces_colliding, ip_frac_faces_colliding
        For N < 2, returns length-0 arrays.
    """
    from itertools import combinations
    from mesh_intersection.bvh_search_tree import BVH

    keys = ("ip_n_collisions", "ip_frac_buffer_filled",
            "ip_n_faces_colliding", "ip_frac_faces_colliding")
    N = verts.shape[0]
    if N < 2:
        return {k: np.zeros((0,), dtype=np.float32) for k in keys}

    F = faces.shape[0]
    pairs = list(combinations(range(N), 2))
    P = len(pairs)

    tri_per_human = verts[:, faces]                       # (N, F, 3, 3)
    idx_i = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    idx_j = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    pair_tri = torch.cat(
        [tri_per_human[idx_i], tri_per_human[idx_j]], dim=1,
    ).contiguous().cuda()                                 # (P, 2F, 3, 3)

    bvh_model = BVH(max_collisions=max_collisions)
    collisions = bvh_model(pair_tri)                      # (P, buf, 2)
    buf_size = collisions.shape[1]

    out = {k: np.zeros((P,), dtype=np.float32) for k in keys}
    for p_idx, (i, j) in enumerate(pairs):
        c = collisions[p_idx]                             # (buf, 2)
        valid = c[:, 0] >= 0
        c = c[valid].long()
        if c.numel() == 0:
            continue
        a, b = c[:, 0], c[:, 1]
        is_cross = ((a < F) & (b >= F)) | ((a >= F) & (b < F))
        c = c[is_cross]
        if c.numel() == 0:
            continue
        a, b = c[:, 0], c[:, 1]
        a_is_i = (a < F)
        face_i = torch.where(a_is_i, a, b).cpu().numpy()
        face_j = (torch.where(a_is_i, b, a) - F).cpu().numpy()

        spi, spj = self_pen_faces_per_human[i], self_pen_faces_per_human[j]
        if spi or spj:
            keep = np.array(
                [(int(fi) not in spi) and (int(fj) not in spj)
                 for fi, fj in zip(face_i, face_j)],
                dtype=bool,
            )
            face_i = face_i[keep]
            face_j = face_j[keep]

        n = int(face_i.size)
        out["ip_n_collisions"][p_idx]       = float(n)
        out["ip_frac_buffer_filled"][p_idx] = n / buf_size
        n_distinct = (
            np.unique(np.concatenate([face_i, face_j + F])).size
            if n > 0 else 0
        )
        out["ip_n_faces_colliding"][p_idx]    = float(n_distinct)
        out["ip_frac_faces_colliding"][p_idx] = n_distinct / (2.0 * F)
    return out


def compute_hh_sdf_penetration(bm_x, rotvec, shape, transl,
                               expression=None, head_joint_idx=15):
    """VolumetricSMPL-SDF human-human intersection metrics for one frame.

    Complement to ``compute_hh_inter_penetration`` (BVH polygon-mesh test):
    this version queries every vertex of body j against body i's learned SDF
    volume for each ordered pair (i, j). An AABB-overlap prefilter drops
    pairs whose bounding boxes are disjoint. Reductions follow the
    "unique-vert" convention -- a vertex inside two other bodies counts
    once.

    Requires ``attach_volume(bm_x)`` (or ``attach_pretrained_volume``) to
    have been called on the smplx model so ``bm_x.volume`` exists.

    Args:
        bm_x:           smplx model with volume attached.
        rotvec:         (N, 53, 3) Human3R axis-angle rotation vectors.
        shape:          (N, num_betas) shape parameters.
        transl:         (N, 3) Human3R head-centered translations.
        expression:     (N, 10) or None.
        head_joint_idx: SMPL-X 'head' joint index (15 in smplx.joint_names).

    Returns:
        dict with two (1,) float numpy arrays so they aggregate the same
        way the BVH metrics do in launch.py:
            hh_sdf_total_depth_mm  -- mean over (body, vert) of the deepest
                                      penetration depth into any other body
                                      (mm); outside verts count as zero.
            hh_sdf_intersection_ratio
                                   -- fraction of (body, vert) entries that
                                      lie inside at least one other body
                                      (0..1).
        Returns length-0 arrays when N < 2 or when no pairs survive the
        AABB prefilter.
    """
    from types import SimpleNamespace
    keys = ("hh_sdf_total_depth_mm", "hh_sdf_intersection_ratio")
    empty = {k: np.zeros((0,), dtype=np.float32) for k in keys}

    n = rotvec.shape[0]
    if n < 2:
        return empty
    if not hasattr(bm_x, "volume"):
        raise RuntimeError(
            "bm_x has no .volume attached; call attach_pretrained_volume() "
            "before compute_hh_sdf_penetration()."
        )

    dev = rotvec.device
    bm_x = bm_x.to(dev)
    with torch.no_grad():
        out = bm_x(
            global_orient=rotvec[:, 0].reshape(n, 3),
            body_pose=rotvec[:, 1:22].reshape(n, 63),
            left_hand_pose=rotvec[:, 22:37].reshape(n, 45),
            right_hand_pose=rotvec[:, 37:52].reshape(n, 45),
            jaw_pose=rotvec[:, 52].reshape(n, 3),
            betas=shape,
            expression=(
                expression if expression is not None
                else bm_x.expression.to(dev).repeat(n, 1)
            ),
            leye_pose=bm_x.leye_pose.to(dev).repeat(n, 1),
            reye_pose=bm_x.reye_pose.to(dev).repeat(n, 1),
            return_full_pose=True,
        )
        verts = out.vertices  # (N, V, 3) pelvis-rooted
        joints = out.joints  # (N, J, 3) pelvis-rooted
        full_pose = out.full_pose  # (N, P) translation-invariant

        shift = transl.to(dev).unsqueeze(1)
        verts = verts + shift
        joints = joints + shift

        i_grid, j_grid = torch.meshgrid(
            torch.arange(n, device=dev),
            torch.arange(n, device=dev),
            indexing='ij',
        )
        keep = i_grid != j_grid
        i_idx = i_grid[keep]
        j_idx = j_grid[keep]

        bb_min = verts.min(dim=1).values
        bb_max = verts.max(dim=1).values
        overlap = ~(
                (bb_max[i_idx] < bb_min[j_idx]).any(dim=-1)
                | (bb_min[i_idx] > bb_max[j_idx]).any(dim=-1)
        )
        if not overlap.any():
            return {k: np.zeros((1,), dtype=np.float32) for k in keys}
        i_idx = i_idx[overlap]
        j_idx = j_idx[overlap]
        n_pairs = i_idx.shape[0]

        points = verts[j_idx]  # (P, V, 3)
        pair_state = SimpleNamespace(
            full_pose=full_pose[i_idx],
            vertices=verts[i_idx],
            joints=joints[i_idx],
        )
        bm_x.volume.detach_cache()
        sdf = bm_x.volume.query(points, pair_state)  # (P, V)

        # Unique-vert reduction: OR / max across all target bodies per source.
        V = sdf.shape[-1]
        depth_per_pair = torch.relu(-sdf)
        max_depth_per_vert = torch.zeros(n, V, device=dev)
        inside_count = torch.zeros(n, V, dtype=torch.long, device=dev)
        j_expand = j_idx.unsqueeze(-1).expand(-1, V)
        max_depth_per_vert.scatter_reduce_(
            0, j_expand, depth_per_pair,
            reduce='amax', include_self=False,
        )
        inside_count.scatter_add_(0, j_expand, (sdf < 0).long())

    total_depth_mm = max_depth_per_vert.mean().item() * 1000.0
    intersection_ratio = (inside_count > 0).float().mean().item()
    return {
        "hh_sdf_total_depth_mm": np.asarray([total_depth_mm], dtype=np.float32),
        "hh_sdf_intersection_ratio": np.asarray([intersection_ratio], dtype=np.float32),
    }


def compute_foot_sliding(target_verts, pred_verts, thr=1e-2):
    """compute foot sliding error
    The foot ground contact label is computed by the threshold of 1 cm/frame
    Args:
        target_verts (N, 6890, 3).
        pred_verts (N, 6890, 3).
    Returns:
        error (N frames in contact).
    """
    assert target_verts.shape == pred_verts.shape
    assert target_verts.shape[-2] == 6890

    # Foot vertices idxs
    foot_idxs = [3216, 3387, 6617, 6787]

    # Compute contact label
    foot_loc = target_verts[:, foot_idxs]
    foot_disp = (foot_loc[1:] - foot_loc[:-1]).norm(2, dim=-1)
    contact = foot_disp[:] < thr

    pred_feet_loc = pred_verts[:, foot_idxs]
    pred_disp = (pred_feet_loc[1:] - pred_feet_loc[:-1]).norm(2, dim=-1)

    error = pred_disp[contact]

    return error.cpu().numpy()

def eval_camcoord(batch, pelvis_idxs=[1, 2], fps=30):
    """
    Args:
        batch (dict): {
            "pred_j3d": (..., J, 3) tensor
            "target_j3d":
            "pred_v3d":
            "target_v3d":
        }
    Returns:
        cam_coord_metrics (dict): {
            "pa_mpjpe": (..., ) numpy array
            "mpjpe":
            "pve":
            "accel":
        }
    """
    # All data is in camera coordinates
    pred_j3d = batch["pred_j3d"]  # (..., J, 3)
    target_j3d = batch["target_j3d"]
    pred_verts = batch["pred_v3d"]
    target_verts = batch["target_v3d"]

    # Center Align by pelvis
    (   ca_pred_j3d, ca_target_j3d, ca_pred_verts, ca_target_verts, pred_pelvis, target_pelvis
     ) = batch_align_by_pelvis(
        [pred_j3d, target_j3d, pred_verts, target_verts], pelvis_idxs
    )

    pa_pred_j3d = batch_compute_similarity_transform_torch(ca_pred_j3d, ca_target_j3d)
    pa_pred_verts = batch_compute_similarity_transform_torch(ca_pred_verts, ca_target_verts)

    # Metrics
    m2mm = 1000

    # metric scale
    rt_error = compute_jpe(pred_pelvis, target_pelvis) * m2mm
    me_mpjpe = compute_jpe(pred_j3d, target_j3d) * m2mm
    me_pve = compute_jpe(pred_verts, target_verts) * m2mm

    # center aligned
    ca_mpjpe = compute_jpe(ca_pred_j3d, ca_target_j3d) * m2mm
    ca_pve = compute_jpe(ca_pred_verts, ca_target_verts) * m2mm
   
    # procrustes aligned
    pa_mpjpe = compute_jpe(pa_pred_j3d, ca_target_j3d) * m2mm
    pa_pve = compute_jpe(pa_pred_verts, ca_target_verts) * m2mm
    
    camcoord_metrics = {
        "me_mpjpe": me_mpjpe,
        "ca_mpjpe": ca_mpjpe,
        "pa_mpjpe": pa_mpjpe,
        "me_pve": me_pve,
        "ca_pve": ca_pve,
        "pa_pve": pa_pve,
        "rt_error": rt_error,
    }
    return camcoord_metrics

def eval_global(batch, subsample=1, pred_only=False):
    """Follow WHAM, the input has skipped invalid frames
    Args:
        batch (dict): {
            "pred_j3d": (F, J, 3) tensor
            "target_j3d":   (omitted when pred_only=True)
            "pred_v3d":
            "target_v3d":   (omitted when pred_only=True)
        }
        pred_only: when True, skip GT-dependent metrics (WA-MPJPE, W-MPJPE,
            RTE, foot-sliding) and return only jitter.
    Returns:
        global_metrics (dict): {
            "wa2_mpjpe": (F, ) numpy array     (omitted when pred_only=True)
            "waa_mpjpe":                       (omitted when pred_only=True)
            "rte":                             (omitted when pred_only=True)
            "jitter":
            "fs":                              (omitted when pred_only=True)
        }
    """
    # All data is in global coordinates
    pred_j3d_glob = batch["pred_j3d"]  # (..., J, 3)
    pred_verts_glob = batch["pred_v3d"]

    if pred_only:
        return {"jitter": compute_jitter(pred_j3d_glob, fps=30)}

    target_j3d_glob = batch["target_j3d"]
    target_verts_glob = batch["target_v3d"]

    seq_length = pred_j3d_glob.shape[0]

    # Use chunk to compare
    chunk_length = int(100 / subsample)
    wa2_mpjpe, waa_mpjpe = [], []
    for start in range(0, seq_length, chunk_length):
        end = min(seq_length, start + chunk_length)

        target_j3d = target_j3d_glob[start:end].clone().cpu()
        pred_j3d = pred_j3d_glob[start:end].clone().cpu()

        w_j3d = first_align_joints(target_j3d, pred_j3d)
        wa_j3d = global_align_joints(target_j3d, pred_j3d)

        wa2_mpjpe.append(compute_jpe(target_j3d, w_j3d))
        waa_mpjpe.append(compute_jpe(target_j3d, wa_j3d))

    # Metrics
    m2mm = 1000
    wa2_mpjpe = np.concatenate(wa2_mpjpe) * m2mm
    waa_mpjpe = np.concatenate(waa_mpjpe) * m2mm

    # Additional Metrics
    rte = compute_rte(target_j3d_glob[:, 0].cpu(), pred_j3d_glob[:, 0].cpu()) * 1e2
    rte_scaled = compute_rte(
        target_j3d_glob[:, 0].cpu(), pred_j3d_glob[:, 0].cpu(), fixed_scale=False) * 1e2
    jitter = compute_jitter(pred_j3d_glob, fps=30)
    foot_sliding = compute_foot_sliding(target_verts_glob, pred_verts_glob) * m2mm

    global_metrics = {
        "wa2_mpjpe": wa2_mpjpe,
        "waa_mpjpe": waa_mpjpe,
        "rte": rte,
        "rte_scaled": rte_scaled,
        "jitter": jitter,
        "fs": foot_sliding,
    }
    return global_metrics