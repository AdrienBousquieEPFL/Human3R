"""Joint post-optimization of Human3R SMPL-X predictions.

A single Adam loop fixes both human-human intersection and per-body
self-penetration with a weighted sum of two VolumetricSMPL-based losses:

    loss = hh_weight       * hh_query_loss(...)
         + selfpen_weight  * selfpen_query_loss(...)
         + pose_prior_weight  * pose_prior     (6D-rep MSE from init)
         + transl_prior_weight * transl_drift  (L2 from init)

No statefulness, no first-frame-only modes. Set ``selfpen_weight=0`` to
disable the selfpen term, ``hh_weight=0`` to disable the human-human term.

Inline usage from ``demo.py`` / ``eval/global_human/launch.py``::

    from post_optimization import build_smpl_layer, optimize_frame_inplace

Standalone batch usage (re-optimize a saved Human3R run, e.g. with new
hyperparameters)::

    python src/post_optimization.py --outdir <human3r_run_dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import roma
import torch
import torch.nn.functional as F
from VolumetricSMPL import attach_volume

import dust3r.utils  # noqa: F401  -- avoid the package's circular import
from dust3r.utils import SMPL_Layer

if TYPE_CHECKING:
    # Only imported from the standalone CLI path; see main().
    from human3r_io import Human3RBatch


# ---------------------------------------------------------------------------
# SMPL_Layer construction
# ---------------------------------------------------------------------------

def build_smpl_layer(
    num_betas: int,
    device: torch.device | str,
    *,
    attach_vol: bool = True,
) -> SMPL_Layer:
    """Construct the SMPL_Layer Human3R uses, optionally with VolumetricSMPL attached.

    The single source of truth for SMPL_Layer construction across demo.py,
    launch.py, and the standalone CLI. All three need the same
    ``type='smplx', gender='neutral', person_center='head'`` config, and
    when post-optimization or VSMPL metrics are enabled, the same
    ``attach_volume`` + ``joint_mapper`` correctness check.

    ``attach_vol=False`` skips volume attachment (use when neither metrics
    nor post-optimization need VolumetricSMPL).
    """
    layer = SMPL_Layer(
        type='smplx', gender='neutral', num_betas=num_betas,
        kid=False, person_center='head',
    )
    if attach_vol:
        attach_volume(layer.bm_x)
        # VolumetricSMPL is keyed on canonical SMPL joint positions; a
        # non-None joint_mapper would silently remap and break SDF encoding.
        assert layer.bm_x.joint_mapper is None, \
            "VolumetricSMPL requires valid SMPL joints as input."
    return layer.to(device)


# ---------------------------------------------------------------------------
# Rotation utilities
# ---------------------------------------------------------------------------

def axis_angle_block_to_6d(block: torch.Tensor, n_joints: int) -> torch.Tensor:
    """Flat axis-angle block ``[N, n_joints*3]`` -> 6D rep ``[N, n_joints, 6]``."""
    rotvec = block.reshape(-1, n_joints, 3)
    rotmat = roma.rotvec_to_rotmat(rotvec)
    return rotmat[..., :, :2].reshape(-1, n_joints, 6)


def assemble_rotvec(
    cs: int,
    device: torch.device,
    dtype: torch.dtype,
    global_orient: torch.Tensor,
    body_pose: torch.Tensor,
    lh: torch.Tensor,
    rh: torch.Tensor,
    jaw: torch.Tensor,
) -> torch.Tensor:
    """Re-stitch the 53-joint axis-angle rotvec from its slices."""
    rv = torch.zeros(cs, 53, 3, device=device, dtype=dtype)
    rv[:, 0] = global_orient
    rv[:, 1:22] = body_pose.view(-1, 21, 3)
    rv[:, 22:37] = lh.view(-1, 15, 3)
    rv[:, 37:52] = rh.view(-1, 15, 3)
    rv[:, 52] = jaw
    return rv


def chunk_frame_ranges(batch: "Human3RBatch", chunk_size: int):
    """Yield ``(f_start, f_end)`` so detections in ``[f_start, f_end)`` fit
    within ``chunk_size`` (or one frame if that frame alone exceeds it).
    """
    ptr = batch.frame_ptr.cpu().numpy()
    F_total = int(ptr.shape[0]) - 1
    f = 0
    while f < F_total:
        accum = 0
        end = f
        while end < F_total:
            n = int(ptr[end + 1] - ptr[end])
            if end > f and accum + n > chunk_size:
                break
            accum += n
            end += 1
        yield f, end
        f = end


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def hh_query_loss(
    smpl_layer: SMPL_Layer,
    verts: torch.Tensor,         # [cs, V, 3]
    joints: torch.Tensor,        # [cs, J, 3]
    rotvec: torch.Tensor,        # [cs, 53, 3]
    frame_ptr_local: torch.Tensor,
) -> torch.Tensor:
    """Human-human penetration via pair-batched ``volume.query``.

    For each in-frame ordered pair ``(i, j)`` (with bbox-overlap prefilter),
    queries body j's verts against body i's volume. Per-pair loss is
    ``relu(-sdf)**2`` summed over (P, V), normalized by pair count P; mean
    over contributing frames. Squared form avoids the "fewer but deeper"
    failure mode of the linear-mean version.
    """
    total = verts.new_zeros(())
    n_chunks_contributing = 0
    F_local = int(frame_ptr_local.shape[0]) - 1

    for f in range(F_local):
        s = int(frame_ptr_local[f])
        e = int(frame_ptr_local[f + 1])
        n = e - s
        if n < 2:
            continue

        idx = torch.arange(s, e, device=verts.device)
        i_grid, j_grid = torch.meshgrid(idx, idx, indexing='ij')
        pair_mask = i_grid != j_grid
        i_idx = i_grid[pair_mask]
        j_idx = j_grid[pair_mask]

        # AABB overlap prefilter (no_grad — used only to drop pairs we
        # don't need to evaluate; surviving pairs still backprop through
        # the full vertex set).
        with torch.no_grad():
            bb_min = verts[s:e].min(dim=1).values
            bb_max = verts[s:e].max(dim=1).values
            il = i_idx - s
            jl = j_idx - s
            overlap = ~(
                (bb_max[il] < bb_min[jl]).any(dim=-1)
                | (bb_min[il] > bb_max[jl]).any(dim=-1)
            )
        if not overlap.any():
            continue
        i_idx = i_idx[overlap]
        j_idx = j_idx[overlap]
        P = i_idx.shape[0]

        points_pair = verts[j_idx]                       # [P, V, 3]
        smpl_state = SimpleNamespace(
            full_pose=rotvec[i_idx].reshape(P, -1),      # [P, 53*3]
            vertices=verts[i_idx],                       # [P, V, 3]
            joints=joints[i_idx],                        # [P, J, 3]
        )
        smpl_layer.bm_x.volume.detach_cache()
        sdf = smpl_layer.bm_x.volume.query(points_pair, smpl_state)  # [P, V]

        total = total + (torch.relu(-sdf) ** 2).sum() / max(P, 1)
        n_chunks_contributing += 1

    return total / max(n_chunks_contributing, 1)


def selfpen_query_loss(
    bm_x,
    rotvec: torch.Tensor,        # [cs, 53, 3]
    shape: torch.Tensor,         # [cs, num_betas]
    expression: torch.Tensor | None,
) -> torch.Tensor:
    """Per-body VolumetricSMPL self-collision loss, averaged over the chunk.

    Translation-invariant (self-penetration is pose-only). Calls the inner
    smplx body directly (not SMPL_Layer.forward) so we get the
    ``return_full_pose=True`` output that ``volume.self_collision_loss``
    expects.
    """
    bm_x.volume.detach_cache()
    cs = rotvec.shape[0]
    kwargs = dict(
        betas=shape,
        global_orient=rotvec[:, 0],
        body_pose=rotvec[:, 1:22].flatten(1),
        left_hand_pose=rotvec[:, 22:37].flatten(1),
        right_hand_pose=rotvec[:, 37:52].flatten(1),
        jaw_pose=rotvec[:, 52:53].flatten(1),
        leye_pose=bm_x.leye_pose.repeat(cs, 1),
        reye_pose=bm_x.reye_pose.repeat(cs, 1),
        return_full_pose=True,
    )
    if expression is not None:
        kwargs['expression'] = expression.flatten(1)
    else:
        kwargs['expression'] = bm_x.expression.repeat(cs, 1)
    out = bm_x(**kwargs)
    return bm_x.volume.self_collision_loss(out).mean()


# ---------------------------------------------------------------------------
# Inner Adam loop
# ---------------------------------------------------------------------------

def _run_chunk_optim(
    smpl_layer: SMPL_Layer,
    rotvec_chunk: torch.Tensor,   # [cs, 53, 3]
    shape_chunk: torch.Tensor,    # [cs, num_betas]
    transl_chunk: torch.Tensor,   # [cs, 3]
    expr_chunk: torch.Tensor | None,  # [cs, 10] or None
    frame_ptr_local: torch.Tensor,    # [F+1] long, indices into [0, cs]
    *,
    device: torch.device,
    max_iters: int,
    lr: float,
    hh_weight: float,
    selfpen_weight: float,
    pose_prior_weight: float,
    transl_prior_weight: float,
    converge_below: float,
    log: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the inner Adam loop on one chunk of detections.

    Pure: no I/O, no chunking, no SMPL_Layer construction. Used by both
    ``optimize_batch`` (multi-chunk CLI driver) and ``optimize_frame_inplace``
    (single-frame inline call). Caller ensures VolumetricSMPL is attached
    and tensors are on ``device``.
    """
    cs = rotvec_chunk.shape[0]
    K_id = torch.eye(3, device=device).unsqueeze(0)

    # Optimizable leaves: body / hand poses and translation.
    body_pose = rotvec_chunk[:, 1:22].reshape(cs, -1).clone().requires_grad_(True)
    lh = rotvec_chunk[:, 22:37].reshape(cs, -1).clone().requires_grad_(True)
    rh = rotvec_chunk[:, 37:52].reshape(cs, -1).clone().requires_grad_(True)
    transl = transl_chunk.clone().requires_grad_(True)

    # Frozen.
    go = rotvec_chunk[:, 0].detach()
    jaw = rotvec_chunk[:, 52].detach()
    shape = shape_chunk.detach()
    expr = None if expr_chunk is None else expr_chunk.detach()

    with torch.no_grad():
        init_body_6d = axis_angle_block_to_6d(body_pose, 21).detach()
        init_lh_6d = axis_angle_block_to_6d(lh, 15).detach()
        init_rh_6d = axis_angle_block_to_6d(rh, 15).detach()
        init_transl = transl.detach().clone()

    K = K_id.expand(cs, -1, -1)

    opt = torch.optim.Adam([body_pose, lh, rh, transl], lr=lr)

    # launch.py wraps the per-frame metric loop in ``torch.no_grad()``; force
    # grad on locally so the Adam step's backward() doesn't raise.
    with torch.enable_grad():
        for step in range(max_iters):
            rv = assemble_rotvec(cs, device, transl.dtype, go, body_pose, lh, rh, jaw)
            out = smpl_layer(rv, shape, transl, None, None, K=K, expression=expr)
            verts = out['smpl_v3d']
            joints = out['smpl_j3d']

            hh = (
                hh_query_loss(smpl_layer, verts, joints, rv, frame_ptr_local)
                if hh_weight > 0.0
                else verts.new_zeros(())
            )
            selfpen = (
                selfpen_query_loss(smpl_layer.bm_x, rv, shape, expr)
                if selfpen_weight > 0.0
                else verts.new_zeros(())
            )
            pose_prior = (
                F.mse_loss(axis_angle_block_to_6d(body_pose, 21), init_body_6d)
                + F.mse_loss(axis_angle_block_to_6d(lh, 15), init_lh_6d)
                + F.mse_loss(axis_angle_block_to_6d(rh, 15), init_rh_6d)
            )
            transl_drift = F.mse_loss(transl, init_transl)
            loss = (
                hh_weight * hh
                + selfpen_weight * selfpen
                + pose_prior_weight * pose_prior
                + transl_prior_weight * transl_drift
            )

            opt.zero_grad()
            loss.backward()
            opt.step()

            penetration = hh.item() + selfpen.item()
            if log and (step % 10 == 0 or step == max_iters - 1):
                print(
                    f'  [{step:04d}/{max_iters}] '
                    f'hh={hh.item():.6f} selfpen={selfpen.item():.6f} '
                    f'pose_prior={pose_prior.item():.6f} '
                    f'transl_drift={transl_drift.item():.6f} '
                    f'loss={loss.item():.6f}'
                )
            if penetration < converge_below:
                if log:
                    print(f'  converged at step {step} '
                          f'(hh+selfpen={penetration:.6e})')
                break

    with torch.no_grad():
        rv_final = assemble_rotvec(
            cs, device, transl.dtype, go,
            body_pose.detach(), lh.detach(), rh.detach(), jaw,
        )
    transl_final = transl.detach()

    del body_pose, lh, rh, transl, opt, out, verts, joints
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return rv_final, transl_final


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def optimize_frame_inplace(
    smpl_layer: SMPL_Layer,
    rotvec: torch.Tensor,         # [N, 53, 3] -- one frame's detections
    shape: torch.Tensor,          # [N, num_betas]
    transl: torch.Tensor,         # [N, 3]
    expression: torch.Tensor | None,  # [N, 10] or None
    *,
    device: torch.device,
    max_iters: int = 100,
    lr: float = 5e-3,
    hh_weight: float = 1e3,
    selfpen_weight: float = 1e3,
    pose_prior_weight: float = 1e2,
    transl_prior_weight: float = 1.0,
    converge_below: float = 1e-6,
    log: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-frame joint optimization for the inline path (launch.py, demo.py).

    Returns ``(rotvec_opt, transl_opt)`` shaped the same as the inputs. No
    ``n < 2`` guard: selfpen still applies to single-person frames, and the
    hh term naturally evaluates to 0 when no pairs exist.
    """
    n = rotvec.shape[0]
    if n == 0:
        return rotvec.detach().clone(), transl.detach().clone()

    # launch.py keeps the smpl_layer parked on CPU between calls and only
    # bounces it to GPU for the optim loop; mirror that contract.
    orig_device = next(smpl_layer.parameters()).device
    smpl_layer.to(device)
    frame_ptr_local = torch.tensor([0, n], dtype=torch.long, device=device)
    try:
        rv_final, transl_final = _run_chunk_optim(
            smpl_layer,
            rotvec.to(device), shape.to(device), transl.to(device),
            None if expression is None else expression.to(device),
            frame_ptr_local,
            device=device,
            max_iters=max_iters, lr=lr,
            hh_weight=hh_weight,
            selfpen_weight=selfpen_weight,
            pose_prior_weight=pose_prior_weight,
            transl_prior_weight=transl_prior_weight,
            converge_below=converge_below,
            log=log,
        )
    finally:
        smpl_layer.to(orig_device)
    return rv_final, transl_final


def optimize_batch(
    batch: "Human3RBatch",
    *,
    device: torch.device,
    max_iters: int = 100,
    lr: float = 5e-3,
    hh_weight: float = 1e3,
    selfpen_weight: float = 1e3,
    pose_prior_weight: float = 1e2,
    transl_prior_weight: float = 1.0,
    chunk_size: int = 8,
    converge_below: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimize body_pose + transl over an entire saved sequence.

    Drives ``_run_chunk_optim`` across frame-aligned chunks of a
    ``Human3RBatch``. Returns ``(rotvec, transl)`` shaped ``[N, ...]``.
    """
    rotvec_out = batch.rotvec.clone().detach()
    transl_out = batch.transl.clone().detach()
    smpl_layer = build_smpl_layer(batch.num_betas, device)

    for f_start, f_end in chunk_frame_ranges(batch, chunk_size):
        s = int(batch.frame_ptr[f_start])
        e = int(batch.frame_ptr[f_end])
        cs = e - s
        n_frames_chunk = f_end - f_start
        if cs == 0:
            continue
        print(f'\n=== frames {f_start}:{f_end}  ({n_frames_chunk} frames, '
              f'{cs} detections) ===')

        frame_ptr_local = batch.frame_ptr[f_start:f_end + 1] - s
        rv_chunk, transl_chunk = _run_chunk_optim(
            smpl_layer,
            batch.rotvec[s:e], batch.shape[s:e], batch.transl[s:e],
            None if batch.expression is None else batch.expression[s:e],
            frame_ptr_local,
            device=device,
            max_iters=max_iters, lr=lr,
            hh_weight=hh_weight,
            selfpen_weight=selfpen_weight,
            pose_prior_weight=pose_prior_weight,
            transl_prior_weight=transl_prior_weight,
            converge_below=converge_below,
            log=True,
        )
        rotvec_out[s:e] = rv_chunk
        transl_out[s:e] = transl_chunk

    return rotvec_out, transl_out


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, required=True,
                        help='Human3R run directory (expects <outdir>/smpl/*.npz).')
    parser.add_argument('--save_dir', type=Path, default=None,
                        help='Defaults to <outdir>_optim.')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--max_iters', type=int, default=100)
    parser.add_argument('--lr', type=float, default=5e-3)
    parser.add_argument('--hh_weight', type=float, default=1e3,
                        help='Weight on the human-human penetration term.')
    parser.add_argument('--selfpen_weight', type=float, default=1e3,
                        help='Weight on the per-body self-penetration term. '
                             'Set to 0 to disable selfpen entirely.')
    parser.add_argument('--pose_prior_weight', type=float, default=1e2,
                        help='Weight on the 6D rotation prior on body / hand poses.')
    parser.add_argument('--transl_prior_weight', type=float, default=1.0,
                        help='Weight on the L2 transl drift from prediction.')
    parser.add_argument('--chunk_size', type=int, default=8,
                        help='Max detections per chunk; chunks respect frame boundaries.')
    parser.add_argument('--converge_below', type=float, default=1e-6,
                        help='Stop a chunk once (hh + selfpen) drops below this.')
    args = parser.parse_args()

    # human3r_io lives at repo root, not under src/. Add repo root to sys.path
    # so this script works when invoked as `python src/post_optimization.py`.
    import sys, os
    _REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from human3r_io import load_sequence, stack_batch, save_optimized_sequence

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    save_dir = args.save_dir or args.outdir.with_name(args.outdir.name + '_optim')

    frames = load_sequence(args.outdir)
    batch = stack_batch(frames).to(device)
    print(f'loaded {len(frames)} frames, {batch.N} total detections, '
          f'num_betas={batch.num_betas}')
    if batch.N == 0:
        print('no humans to optimize; exiting')
        return

    rotvec_opt, transl_opt = optimize_batch(
        batch,
        device=device,
        max_iters=args.max_iters,
        lr=args.lr,
        hh_weight=args.hh_weight,
        selfpen_weight=args.selfpen_weight,
        pose_prior_weight=args.pose_prior_weight,
        transl_prior_weight=args.transl_prior_weight,
        chunk_size=args.chunk_size,
        converge_below=args.converge_below,
    )

    # save_optimized_sequence reads transl from batch.transl; swap in the
    # optimized values so the npz dumps reflect the new positions.
    batch.transl = transl_opt

    written = save_optimized_sequence(save_dir, batch, rotvec_opt)
    print(f'wrote {len(written)} frames under {save_dir}')


if __name__ == '__main__':
    main()
