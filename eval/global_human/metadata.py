import os
import torch
import numpy as np
import pickle
from eval.global_human.data_utils import *

# Define the merged dataset metadata dictionary

def create_emdb(split):
    return {
        "img_path": "/work/courses/digital_human/team8/dataset",
        "dir_path_func": lambda img_path, seq: os.path.join(f"{img_path}/{seq}/images"),
        "seq_list": None,
        "full_seq": True,
        "mask_path_func": lambda filelist: [],
        "split": split,
        "subsample": 1,
        "get_view_func": lambda inputs: load_view_emdb(*inputs),
        "get_seq_func": lambda img_path, split, annots: get_seq_emdb(img_path, split, annots),
        "get_annot_func": lambda img_path, split: get_annot_emdb(img_path, split),
        "is_global": lambda split: {1: False, 2: True}[split],
    }

dataset_metadata = {
    "bedlam": {
        "img_path": "/path/to/processed_bedlam",
        "dir_path_func": lambda img_path, seq: os.path.join(f"{img_path}/Test/{seq}/rgb"),
        "seq_list": None,
        "full_seq": True,
        "mask_path_func": lambda filelist: [f.replace("/rgb/", "/mask/") for f in filelist],
        "split": "Test",
        "subsample": 25, # 25 is used in Multi-HMR's code
        "get_view_func": lambda inputs: load_view_bedlam(*inputs[:2]),
        "get_seq_func": None,
        "is_global": lambda split: False,
    },
    "3dpw": {
        "img_path": "/path/to/3DPW",
        "dir_path_func": lambda img_path, seq: os.path.join(f"{img_path}/imageFiles/{seq}"),
        "seq_list": None,
        "full_seq": True,
        "mask_path_func": lambda filelist: [],
        "split": "test",
        "subsample": 1,
        "get_view_func": lambda inputs: load_view_3dpw(*inputs[:3]),
        "get_seq_func": lambda img_path, split, annots: get_seq_3dpw(img_path, split, annots),
        "get_annot_func": lambda img_path, split: get_annot(img_path, split, "3dpw"),
        "is_global": lambda split: False,
    },
    "emdb1": create_emdb(1),
    "emdb2": create_emdb(2),
    "custom": {
        "img_path": "/work/courses/digital_human/team8/dataset",
        "dir_path_func": lambda img_path, seq: _custom_dir_path(img_path, seq),
        "seq_list": None,
        "full_seq": True,
        "mask_path_func": lambda filelist: [],
        "split": "",
        "subsample": 1,
        "get_view_func": lambda inputs: _custom_get_view(inputs),
        "get_seq_func": lambda img_path, split, annots: get_seq_custom(img_path, split, annots),
        "get_annot_func": lambda img_path, split: get_annot_custom(img_path, split),
        "is_global": lambda split: True,
    },
    "rich": {
        "img_path": "/path/to/RICH",
        "dir_path_func": lambda img_path, seq: os.path.join(f"{img_path}/{seq}"),
        "seq_list": None,
        "full_seq": True,
        "mask_path_func": lambda filelist: [],
        "split": "test",
        "subsample": 1,
        "get_view_func": lambda inputs: load_view_rich(*inputs),
        "get_seq_func": lambda img_path, split, annots: get_seq_rich(img_path, split, annots),
        "get_annot_func": lambda img_path, split: get_annot_rich(),
        "is_global": lambda split: True,
    }
}


def get_annot(img_path, split, dataset):
    annot_file = os.path.join(f"eval/global_human/annots/{dataset}_{split}.pkl")
    with open(annot_file, 'rb') as f:
        annots = pickle.load(f)
    return annots

def get_annot_emdb(img_path, split):
    annots = {}
    for pkl_name in EMDB_LIST[split]:
        data = load_pkl(os.path.join(img_path, pkl_name))
        annots[data["name"]] = data
    return annots

def get_annot_rich():
    """
    For annotations of RICH dataset, 
    please download from https://github.com/zju3dv/GVHMR/blob/main/docs/INSTALL.md#inputs--outputs
    """
    annot_path = os.path.join(os.path.dirname(__file__), "annots/RICH")
    annots = torch.load(os.path.join(annot_path, "hmr4d_support/rich_test_labels.pt"))
    cam_params = torch.load(os.path.join(annot_path, "resource/cam2params.pt"))

    for vid in list(annots.keys()):
        _, sname, cname = vid.split("/")
        scene = sname.split("_")[0]
        cid = int(cname.split("_")[1])
        cam_key = f"{scene}_{cid}"
        annots[vid]["T_w2c"], annots[vid]["K"] = cam_params[cam_key]
    
    return annots

def get_seq_emdb(img_path, split, annots=None):
    if annots is None:
        annots = get_annot_emdb(img_path, split)

    seq_list = list(annots.keys())
    seq_to_images = {}
    for seq in seq_list:
        mask = annots[seq]["mask"]
        seq_images_dir = os.path.join(img_path, seq, "images")
        all_images = np.array(sorted(os.listdir(seq_images_dir)))
        seq_to_images[seq] = all_images[mask].tolist()

    return seq_list, seq_to_images

def get_seq_rich(img_path, split, annots=None):
    if annots is None:
        annots = get_annot_rich()

    seq_list = list(annots.keys())

    seq_to_images = {}
    for seq in seq_list:
        mask = annots[seq]["frame_id"]
        seq_images_dir = os.path.join(img_path, seq)
        all_images = np.array(sorted(os.listdir(seq_images_dir)))
        seq_to_images[seq] = all_images[mask].tolist()

    return seq_list, seq_to_images

def get_seq_3dpw(img_path, split, annots=None):
    if annots is None:
        annots = get_annot(img_path, split, "3dpw")

    imagenames = sorted(annots.keys())

    seq_to_images = {}
    for imgname in imagenames:
        seq, image = imgname.split('/')
        seq_to_images.setdefault(seq, []).append(image)

    return list(seq_to_images.keys()), seq_to_images

def load_view_bedlam(img_paths, images):
    max_humans = 10
    smpl_key2shape = {
        'smplx_root_pose': (1, 3), 
        'smplx_body_pose': (21, 3), 
        'smplx_jaw_pose': (1, 3), 
        'smplx_leye_pose': (1, 3), 
        'smplx_reye_pose': (1, 3), 
        'smplx_left_hand_pose': (15, 3), 
        'smplx_right_hand_pose': (15, 3), 
        'smplx_shape': (11,), 
        'smplx_transl': (3,), 
        'smplx_gender_id': (),
        }
    for img_path, image in zip(img_paths, images):
        # load camera
        cam_path = img_path.replace("/rgb/", "/cam/").replace(".png", ".npz")
        cam = np.load(cam_path)
        camera_pose = cam["pose"]
        intrinsics = cam["intrinsics"]

        # calculate scale factor
        fy_scale, fx_scale = (image['true_shape'] / image['ori_shape'])[0]

        # update intrinsics
        intrinsics[0, 0] *= fx_scale  # fx
        intrinsics[1, 1] *= fy_scale  # fy
        intrinsics[0, 2] *= fx_scale  # cx
        intrinsics[1, 2] *= fy_scale  # cy

        # load smpl
        annot_file = img_path.replace("/rgb/", "/smpl/").replace(".png", ".pkl")
        annots = []
        smpl_mask = np.zeros(max_humans, dtype=np.bool_)

        if os.path.isfile(annot_file):
            with open(annot_file, 'rb') as f:
                annots = pickle.load(f)
            humans = [hum for hum in annots]
            # humans = [hum for hum in annots if hum['smplx_transl'][-1] > 0.01] # the person should be in front of the camera
            if len(humans) > 0:
                smpl_mask[:len(humans)] = 1.
                l_dist = [hum['smplx_transl'][-1] for hum in humans]
                indexed_lst = list(enumerate(l_dist))
                sorted_indexed = sorted(indexed_lst, key=lambda x: x[1], reverse=False)
                sorted_indices = [index for index, _ in sorted_indexed]
                annots = [humans[h_idx] for h_idx in sorted_indices]

                # Update smplx_gender - 0=neutral - 1=male - 2=female - kids?
                for hum in annots:
                    hum['smplx_gender_id'] = np.asarray({'neutral': 0}[hum['smplx_gender']])

        smpl_dict = {}
        for k, shape in smpl_key2shape.items():
            smpl_dict[k] = np.zeros((max_humans, *shape), dtype=np.float32)
            if len(humans) > 0:
                for h in range(len(humans)):
                    smpl_dict[k][h] = annots[h][k].astype(np.float32)

        image.update({
            'camera_pose': camera_pose.astype(np.float32),
            'intrinsics': intrinsics.astype(np.float32),
            'smpl_mask': smpl_mask,
            **smpl_dict,
        })

    return images

def load_view_3dpw(img_paths, images, annots):
    max_humans = 2
    smpl_key2shape = {
        'smpl_root_pose': (1, 3), 
        'smpl_body_pose': (23, 3), 
        'smpl_shape': (10,), 
        'smpl_transl': (3,), 
        'smpl_gender_id': (),
        }

    for img_path, image in zip(img_paths, images):
        img_key = '/'.join(img_path.split('/')[-2:])

        # load camera
        T_w2c = annots[img_key]["cam_poses"]
        camera_pose = np.linalg.inv(T_w2c) # T_c2w
        focal = annots[img_key]["focal"]
        princpt = annots[img_key]["princpt"]
        intrinsics = np.array([
            [focal[0], 0, princpt[0]],
            [0, focal[1], princpt[1]],
            [0, 0, 1]
        ], dtype=np.float32)

        # calculate scale factor
        fy_scale, fx_scale = (image['true_shape'] / image['ori_shape'])[0]

        # update intrinsics
        intrinsics[0, 0] *= fx_scale  # fx
        intrinsics[1, 1] *= fy_scale  # fy
        intrinsics[0, 2] *= fx_scale  # cx
        intrinsics[1, 2] *= fy_scale  # cy

        # load smpl
        humans = annots[img_key]["humans"]
        smpl_mask = np.zeros(max_humans, dtype=np.bool_)

        if len(humans) > 0:
            smpl_mask[:len(humans)] = 1.
            l_dist = [hum['smpl_transl'][-1] for hum in humans]
            indexed_lst = list(enumerate(l_dist))
            sorted_indexed = sorted(indexed_lst, key=lambda x: x[1], reverse=False)
            sorted_indices = [index for index, _ in sorted_indexed]
            annots_humans = [humans[h_idx] for h_idx in sorted_indices]

            # Update smplx_gender - 0=neutral - 1=male - 2=female - kids?
            for hum in annots_humans:
                hum['smpl_gender_id'] = np.asarray({'male': 1, 'female': 2}[hum['smpl_gender']])

        smpl_dict = {}
        for k, shape in smpl_key2shape.items():
            smpl_dict[k] = np.zeros((max_humans, *shape), dtype=np.float32)
            if len(humans) > 0:
                for h in range(len(humans)):
                    smpl_dict[k][h] = annots_humans[h][k].astype(np.float32)

        image.update({
            'camera_pose': camera_pose.astype(np.float32),
            'T_w2c': T_w2c.astype(np.float32),
            'intrinsics': intrinsics.astype(np.float32),
            'smpl_mask': smpl_mask,
            **smpl_dict,
        })

    return images

def load_view_emdb(img_paths, images, annots, indices):
    seq = '/'.join(img_paths[0].split('/')[-4:-2])
    gender = annots[seq]['gender']
    masks = annots[seq]['mask']

    # load camera
    T_w2c = annots[seq]['T_w2c'][masks] # (n_frame,4,4)
    camera_poses = np.linalg.inv(T_w2c) # T_c2w: (n_frame,4,4)
    intrinsics = annots[seq]['K_fullimg'].copy() # (3,3)

    # update intrinsics
    fy_scale, fx_scale = (
        images[0]['true_shape'] / images[0]['ori_shape'])[0]
    intrinsics[0, 0] *= fx_scale  # fx
    intrinsics[1, 1] *= fy_scale  # fy
    intrinsics[0, 2] *= fx_scale  # cx
    intrinsics[1, 2] *= fy_scale  # cy

    # load smpl
    smpl_params = annots[seq]['smpl_params']    # world space

    max_humans = 1
    smpl_key2shape = {
        'smpl_root_pose_w': (1, 3), 
        'smpl_body_pose': (23, 3), 
        'smpl_shape': (10,), 
        'smpl_transl_w': (3,), 
        }

    for img_id, image in zip(indices, images):
        smpl_mask = np.ones(max_humans, dtype=np.bool_)
        smpl_dict = {}
        for k, shape in smpl_key2shape.items():
            smpl_dict[k] = np.zeros((max_humans, *shape), dtype=np.float32)
            smpl_dict[k][0] = smpl_params[k][masks][img_id].reshape(*shape).astype(np.float32)

        image.update({
            'T_w2c': T_w2c[img_id].astype(np.float32),
            'camera_pose': camera_poses[img_id].astype(np.float32),
            'intrinsics': intrinsics.astype(np.float32),
            'smpl_mask': smpl_mask,
            'smpl_gender_id': np.asarray({'male': 1, 'female': 2}[gender]),
            **smpl_dict,
        })

    return images

# --- Custom (mixed-tag) dataset ----------------------------------------
# The custom dataset reads a user-supplied txt file (path stashed onto
# ``dataset_metadata["custom"]["seq_list_file"]`` by ``launch.py`` before
# ``get_seq_list`` runs) listing tagged sequences:
#
#     emdb:P2/19_indoor_walk_off_mvs
#     video:GoodMornin1
#
# ``emdb`` sequences go through the standard EMDB GT pipeline.
# ``video`` sequences have no GT and only prediction-only metrics are
# computed downstream.
#
# Because ``dir_path_func`` and ``get_view_func`` only receive
# ``(img_path, seq)`` / ``(img_paths, images, annots, indices)`` and not the
# per-seq tag, we keep a small module-level registry populated by
# ``get_annot_custom``. Each entry carries the tag plus the EMDB ``data``
# dict (for emdb-tagged seqs) so the per-frame loader can find it.

_CUSTOM_REGISTRY = {}  # seq_name -> {"tag": "emdb"|"video", "data": dict|None}


def _custom_dir_path(img_path, seq):
    tag = _CUSTOM_REGISTRY.get(seq, {}).get("tag")
    if tag == "emdb":
        return os.path.join(img_path, seq, "images")
    return os.path.join(img_path, seq)


def _custom_get_view(inputs):
    img_paths, images, annots, indices = inputs
    # Identify the seq via the per-tag layout. EMDB frames live at
    # ``<root>/<P>/<seq>/images/<frame>`` (seq is the join of the two parts
    # above ``images``); video frames live at ``<root>/<seq>/<frame>``.
    parts = img_paths[0].split('/')
    emdb_seq = '/'.join(parts[-4:-2])
    video_seq = parts[-2]
    if emdb_seq in _CUSTOM_REGISTRY:
        seq = emdb_seq
    elif video_seq in _CUSTOM_REGISTRY:
        seq = video_seq
    else:
        raise KeyError(
            f"Could not resolve seq for {img_paths[0]!r}; "
            f"checked {emdb_seq!r} and {video_seq!r} in registry "
            f"{list(_CUSTOM_REGISTRY)}"
        )
    tag = _CUSTOM_REGISTRY[seq]["tag"]
    if tag == "emdb":
        return load_view_emdb(img_paths, images, annots, indices)
    return load_view_video(img_paths, images, indices, seq)


def get_annot_custom(img_path, split):
    """Build the ``annots`` dict for a custom mixed-tag run.

    The txt file path is read from ``dataset_metadata["custom"]["seq_list_file"]``
    (stashed there by ``launch.py``). For ``emdb`` lines we load the same
    pkl ``data`` dict ``get_annot_emdb`` would; for ``video`` lines we just
    register the tag so the dispatch sites can route correctly.
    """
    seq_list_file = dataset_metadata["custom"].get("seq_list_file")
    if not seq_list_file:
        raise RuntimeError(
            "custom dataset requires --seq_list_file; "
            "expected dataset_metadata['custom']['seq_list_file'] to be set"
        )

    parsed = parse_seq_list_file(seq_list_file)
    _CUSTOM_REGISTRY.clear()
    annots = {}

    # Build a lookup from emdb seq-name (e.g. "P2/19_indoor_walk_off_mvs")
    # to its pkl path. EMDB_LIST entries look like
    # "P2/19_indoor_walk_off_mvs/P2_19_indoor_walk_off_mvs_data.pkl".
    emdb_pkl_by_seq = {}
    for split_id in (1, 2):
        for pkl_name in EMDB_LIST[split_id]:
            seq_name = '/'.join(pkl_name.split('/')[:2])
            emdb_pkl_by_seq[seq_name] = pkl_name

    emdb_root = "/work/courses/digital_human/team8/dataset"

    for tag, name in parsed:
        if tag == "emdb":
            pkl_name = emdb_pkl_by_seq.get(name)
            if pkl_name is None:
                raise ValueError(
                    f"emdb sequence {name!r} not found in EMDB1_LIST/EMDB2_LIST; "
                    f"expected the short seq form like 'P2/19_indoor_walk_off_mvs'"
                )
            data = load_pkl(os.path.join(emdb_root, pkl_name))
            seq_key = data["name"]
            annots[seq_key] = data
            _CUSTOM_REGISTRY[seq_key] = {"tag": "emdb", "data": data}
        elif tag == "video":
            _CUSTOM_REGISTRY[name] = {"tag": "video", "data": None}
            # annots[name] left absent on purpose; video views don't read it.
        else:
            raise ValueError(f"unknown tag {tag!r} for {name!r}")

    return annots


def get_seq_custom(img_path, split, annots):
    """Return (seq_list, seq_to_images) for the custom mixed-tag run."""
    seq_list = []
    seq_to_images = {}
    for seq_name, entry in _CUSTOM_REGISTRY.items():
        if entry["tag"] == "emdb":
            data = entry["data"]
            mask = data["mask"]
            seq_images_dir = os.path.join(img_path, seq_name, "images")
            all_images = np.array(sorted(os.listdir(seq_images_dir)))
            seq_to_images[seq_name] = all_images[mask].tolist()
        else:  # video
            seq_images_dir = os.path.join(img_path, seq_name)
            if not os.path.isdir(seq_images_dir):
                raise FileNotFoundError(
                    f"video sequence directory not found: {seq_images_dir}"
                )
            exts = {".jpg", ".jpeg", ".png"}
            frames = sorted(
                f for f in os.listdir(seq_images_dir)
                if os.path.splitext(f)[1].lower() in exts
            )
            if not frames:
                raise FileNotFoundError(
                    f"no image frames found in {seq_images_dir}"
                )
            seq_to_images[seq_name] = frames
        seq_list.append(seq_name)
    return seq_list, seq_to_images


def load_view_video(img_paths, images, indices, seq):
    """Per-frame loader for raw video sequences (no GT).

    Provides identity camera_pose / T_w2c, a sensible fake K derived from
    image dims, and zero-filled SMPL fields with smpl_mask=False so the
    standard GT path can run as a no-op (it just populates K_mhmr /
    img_mhmr on the view, which the inference model needs).
    """
    max_humans = 1
    smpl_key2shape = {
        'smpl_root_pose_w': (1, 3),
        'smpl_body_pose': (23, 3),
        'smpl_shape': (10,),
        'smpl_transl_w': (3,),
    }

    for image in images:
        H, W = image['true_shape'][0]
        H, W = int(H), int(W)
        focal = float(max(H, W))
        intrinsics = np.array([
            [focal, 0,     W / 2.0],
            [0,     focal, H / 2.0],
            [0,     0,     1.0],
        ], dtype=np.float32)

        T_w2c = np.eye(4, dtype=np.float32)
        camera_pose = np.eye(4, dtype=np.float32)

        smpl_mask = np.zeros(max_humans, dtype=np.bool_)
        smpl_dict = {
            k: np.zeros((max_humans, *shape), dtype=np.float32)
            for k, shape in smpl_key2shape.items()
        }

        image.update({
            'T_w2c': T_w2c,
            'camera_pose': camera_pose,
            'intrinsics': intrinsics,
            'smpl_mask': smpl_mask,
            'smpl_gender_id': np.asarray(0),  # neutral
            **smpl_dict,
        })

    return images


def load_view_rich(img_paths, images, annots, indices):
    seq = '/'.join(img_paths[0].split('/')[-4:-1])
    gender = annots[seq]['gender']

    # load camera
    T_w2c = annots[seq]['T_w2c'].numpy() # (4,4)
    camera_poses = np.linalg.inv(T_w2c) # T_c2w: (4,4)
    intrinsics = annots[seq]['K'].numpy().copy() # (3,3)

    # update intrinsics
    fy_scale, fx_scale = (
        images[0]['true_shape'] / images[0]['ori_shape'])[0]
    intrinsics[0, 0] *= fx_scale  # fx
    intrinsics[1, 1] *= fy_scale  # fy
    intrinsics[0, 2] *= fx_scale  # cx
    intrinsics[1, 2] *= fy_scale  # cy

    # load smpl
    smpl_params = annots[seq]['gt_smplx_params']    # world space

    max_humans = 1
    smpl_key2shape = {
        'global_orient': (1, 3), 
        'body_pose': (21, 3), 
        'betas': (10,), 
        'transl': (3,), 
        }

    for img_id, image in zip(indices, images):
        smpl_mask = np.ones(max_humans, dtype=np.bool_)
        smpl_dict = {}
        for k, shape in smpl_key2shape.items():
            smpl_dict['smplx_'+k] = np.zeros((max_humans, *shape), dtype=np.float32)
            smpl_dict['smplx_'+k][0] = smpl_params[k][img_id].reshape(*shape).numpy().astype(np.float32)

        image.update({
            'T_w2c': T_w2c.astype(np.float32),
            'camera_pose': camera_poses.astype(np.float32),
            'intrinsics': intrinsics.astype(np.float32),
            'smpl_mask': smpl_mask,
            'smplx_gender_id': np.asarray({'male': 1, 'female': 2}[gender]),
            **smpl_dict,
        })

    return images
