# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# modified from DUSt3R

import numpy as np
import torch
from dust3r.utils.geometry import xy_grid


def _import_attach_volume():
    from VolumetricSMPL import attach_volume
    return attach_volume


def attach_pretrained_volume(parametric_body, device):
    """Attach VolumetricSMPL and load weights on the requested device."""
    attach_volume = _import_attach_volume()
    attach_volume(parametric_body, pretrained=False, device=device)
    checkpoint = (
        "https://github.com/markomih/VolumetricSMPL/blob/dev/models/"
        f"VolumetricSMPL_{parametric_body.volume.model_type}_{parametric_body.gender}.ckpt?raw=true"
    )
    state_dict = torch.hub.load_state_dict_from_url(
        checkpoint,
        progress=True,
        map_location=torch.device(device),
    )
    parametric_body.volume.load_state_dict(state_dict["state_dict"])
    return parametric_body.to(device=device)


def _smplx_volume_output(smplx_layer, pose, shape, expression):
    batch_size = pose.shape[0]
    kwargs = {
        "betas": shape,
        "global_orient": pose[:, 0],
        "body_pose": pose[:, 1:22].flatten(1),
        "left_hand_pose": pose[:, 22:37].flatten(1),
        "right_hand_pose": pose[:, 37:52].flatten(1),
        "jaw_pose": pose[:, 52:53].flatten(1),
        "leye_pose": smplx_layer.leye_pose.repeat(batch_size, 1),
        "reye_pose": smplx_layer.reye_pose.repeat(batch_size, 1),
        "return_full_pose": True,
    }
    if expression is not None:
        kwargs["expression"] = expression.flatten(1)
    else:
        kwargs["expression"] = smplx_layer.expression.repeat(batch_size, 1)
    return smplx_layer(**kwargs)


def volumetric_smpl_selfpen_loss(smplx_layer, pose, shape, expression=None):
    """VolumetricSMPL self-intersection loss for SMPL-X pose post-optimization."""
    smplx_layer.volume.detach_cache()
    smpl_volume_out = _smplx_volume_output(smplx_layer, pose, shape, expression)
    return smplx_layer.volume.self_collision_loss(smpl_volume_out).mean()


def optimize_smpl_selfpen(
    smplx_layer,
    pose,
    shape,
    expression=None,
    steps=10,
    lr=1e-3,
    pose_anchor_weight=1.0,
    optimize_device="cpu",
):
    """Post-optimize SMPL-X pose while staying close to the Human3R pose."""
    if steps <= 0 or pose.shape[0] == 0:
        return pose, {
            "initial_loss": 0.0,
            "final_loss": 0.0,
            "initial_pose_mse": 0.0,
            "final_pose_mse": 0.0,
            "max_abs_pose_delta": 0.0,
            "pose_anchor_weight": pose_anchor_weight,
            "steps": 0,
            "device": str(optimize_device),
        }

    output_device = pose.device
    original_device = next(smplx_layer.parameters()).device
    optimize_device = torch.device(optimize_device)

    smplx_layer.volume.detach_cache()
    smplx_layer.to(optimize_device)
    pose_anchor = pose.detach().to(optimize_device)
    opt_pose = pose_anchor.clone().requires_grad_(True)
    shape = shape.detach().to(optimize_device)
    expression = (
        expression.detach().to(optimize_device) if expression is not None else None
    )
    optimizer = torch.optim.Adam([opt_pose], lr=lr)
    initial_loss = None
    final_loss = None
    initial_pose_mse = 0.0
    final_pose_mse = 0.0
    max_abs_pose_delta = 0.0
    n_steps = 0

    was_training = smplx_layer.training
    smplx_layer.eval()
    try:
        with torch.enable_grad():
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                selfpen_loss = volumetric_smpl_selfpen_loss(
                    smplx_layer, opt_pose, shape, expression
                )
                pose_anchor_loss = (opt_pose - pose_anchor).square().mean()
                loss = selfpen_loss + pose_anchor_weight * pose_anchor_loss
                if initial_loss is None:
                    initial_loss = float(selfpen_loss.detach().cpu())
                    initial_pose_mse = float(pose_anchor_loss.detach().cpu())
                final_loss = float(selfpen_loss.detach().cpu())
                final_pose_mse = float(pose_anchor_loss.detach().cpu())
                if not torch.isfinite(loss) or final_loss <= 1e-8:
                    break
                loss.backward()
                optimizer.step()
                n_steps += 1
        if initial_loss is not None:
            final_loss = float(
                volumetric_smpl_selfpen_loss(
                    smplx_layer, opt_pose, shape, expression
                ).detach().cpu()
            )
            pose_delta = opt_pose.detach() - pose_anchor
            final_pose_mse = float(pose_delta.square().mean().detach().cpu())
            max_abs_pose_delta = float(pose_delta.abs().max().detach().cpu())
    finally:
        if was_training:
            smplx_layer.train()
        smplx_layer.volume.detach_cache()
        smplx_layer.to(original_device)

    return opt_pose.detach().to(output_device), {
        "initial_loss": 0.0 if initial_loss is None else initial_loss,
        "final_loss": 0.0 if final_loss is None else final_loss,
        "initial_pose_mse": initial_pose_mse,
        "final_pose_mse": final_pose_mse,
        "max_abs_pose_delta": max_abs_pose_delta,
        "pose_anchor_weight": pose_anchor_weight,
        "steps": n_steps,
        "device": str(optimize_device),
    }


def should_optimize_selfpen(enabled, scope, first_frame_done, steps):
    """Pure predicate: should we run VolumetricSMPL self-penetration opt this frame?"""
    if not enabled or steps <= 0:
        return False
    return scope == "all" or not first_frame_done


def maybe_optimize_selfpen(
    smplx_layer,
    pose,
    shape,
    expression,
    *,
    enabled,
    scope,
    first_frame_done,
    steps=10,
    lr=1e-3,
    pose_anchor_weight=1.0,
    optimize_device="cpu",
    frame_idx=0,
    log=True,
):
    """Conditionally apply optimize_smpl_selfpen for one frame.

    Returns (possibly_optimized_pose, updated_first_frame_done). Pose is
    returned unchanged (and first_frame_done untouched) when the predicate
    decides to skip.
    """
    if (
        not should_optimize_selfpen(enabled, scope, first_frame_done, steps)
        or pose.shape[0] == 0
    ):
        return pose, first_frame_done
    new_first_frame_done = first_frame_done or scope == "begin"
    opt_pose, stats = optimize_smpl_selfpen(
        smplx_layer, pose, shape, expression,
        steps=steps, lr=lr,
        pose_anchor_weight=pose_anchor_weight,
        optimize_device=optimize_device,
    )
    if log:
        print(
            f"[VolumetricSMPL:selfpen] Frame {frame_idx:06d}: "
            f"{stats['initial_loss']:.6f} -> {stats['final_loss']:.6f}, "
            f"pose_mse={stats['final_pose_mse']:.6e}, "
            f"max_delta={stats['max_abs_pose_delta']:.6f} "
            f"in {stats['steps']} steps on {stats['device']}"
        )
    return opt_pose, new_first_frame_done


def estimate_focal_knowing_depth(
    pts3d, pp, focal_mode="median", min_focal=0.0, max_focal=np.inf
):
    """Reprojection method, for when the absolute depth is known:
    1) estimate the camera focal using a robust estimator
    2) reproject points onto true rays, minimizing a certain error
    """
    B, H, W, THREE = pts3d.shape
    assert THREE == 3

    pixels = xy_grid(W, H, device=pts3d.device).view(1, -1, 2) - pp.view(
        -1, 1, 2
    )  # B,HW,2
    pts3d = pts3d.flatten(1, 2)  # (B, HW, 3)

    if focal_mode == "median":
        with torch.no_grad():

            u, v = pixels.unbind(dim=-1)
            x, y, z = pts3d.unbind(dim=-1)
            fx_votes = (u * z) / x
            fy_votes = (v * z) / y

            f_votes = torch.cat((fx_votes.view(B, -1), fy_votes.view(B, -1)), dim=-1)
            focal = torch.nanmedian(f_votes, dim=-1).values

    elif focal_mode == "weiszfeld":

        xy_over_z = (pts3d[..., :2] / pts3d[..., 2:3]).nan_to_num(
            posinf=0, neginf=0
        )  # homogeneous (x,y,1)

        dot_xy_px = (xy_over_z * pixels).sum(dim=-1)
        dot_xy_xy = xy_over_z.square().sum(dim=-1)

        focal = dot_xy_px.mean(dim=1) / dot_xy_xy.mean(dim=1)

        for iter in range(10):

            dis = (pixels - focal.view(-1, 1, 1) * xy_over_z).norm(dim=-1)

            w = dis.clip(min=1e-8).reciprocal()

            focal = (w * dot_xy_px).mean(dim=1) / (w * dot_xy_xy).mean(dim=1)
    else:
        raise ValueError(f"bad {focal_mode=}")

    focal_base = max(H, W) / (
        2 * np.tan(np.deg2rad(60) / 2)
    )  # size / 1.1547005383792515
    focal = focal.clip(min=min_focal * focal_base, max=max_focal * focal_base)

    return focal
