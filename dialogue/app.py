"""DyStream motion generation and LIA reference encoding."""

import os
import sys
import tempfile
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import librosa
import cv2
import imageio

from PIL import Image
import torchvision.transforms as T
from omegaconf import OmegaConf
from diffusers import FlowMatchEulerDiscreteScheduler
from torch_ema import ExponentialMovingAverage

# ────────────────────────────────────────────────────────────────────────────
# Path setup
# ────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
VIS_DIR = os.path.join(PROJECT_ROOT, "tools", "visualization_0416")
VIS_MODEL_DIR = os.path.join(VIS_DIR, "utils", "model_0506")

# 1) Add project root first and grab what we need
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import project-level helpers immediately (before VIS paths pollute sys.path)
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location("project_utils", os.path.join(PROJECT_ROOT, "utils.py"))
_project_utils = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_project_utils)

instantiate_motion_gen = _project_utils.instantiate_motion_gen
Config = _project_utils.Config

# 2) Add VIS_DIR to sys.path (for utils.face_detector etc.)
#    Do NOT add VIS_MODEL_DIR directly – it has its own `model/` package that
#    would shadow the project-root `model/` package.  Instead, we merge the two
#    `model` package namespaces below.
if VIS_DIR not in sys.path:
    sys.path.append(VIS_DIR)

# 3) Merge the two `model` namespaces so that both
#    `model.motion_generation.*` (project root) and
#    `model.head_animation.*`   (vis tools) are importable.
import model as _model_pkg  # loads PROJECT_ROOT/model
_vis_model_dir_model = os.path.join(VIS_MODEL_DIR, "model")
if _vis_model_dir_model not in _model_pkg.__path__:
    _model_pkg.__path__.append(_vis_model_dir_model)

# ────────────────────────────────────────────────────────────────────────────
# Global model holders (lazy-loaded)
# ────────────────────────────────────────────────────────────────────────────
_dystream_model = None
_dystream_cfg = None
_dystream_ema = None
_noise_scheduler = None
_vis_ctx = None  # visualization context: transform, face_encoder, flow_estimator, face_generator
_motion_encoder = None  # for extracting motion latent from image
_face_detector = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ────────────────────────────────────────────────────────────────────────────
# Model Loading
# ────────────────────────────────────────────────────────────────────────────

def load_dystream_model():
    """Load the DyStream motion generation model."""
    global _dystream_model, _dystream_cfg, _dystream_ema, _noise_scheduler

    if _dystream_model is not None:
        return

    print("[DyStream] Loading motion generation model...")
    config_path = os.path.join(PROJECT_ROOT, "configs", "motion_gen", "sample.yaml")

    # Build config with overrides (same as run.sh)
    override_args = {
        "exp_name": "opendialogue",
        "model.module_name": "model.motion_generation.motion_gen_gpt_flowmatching_addaudio_linear_twowavencoder",
        "resume_ckpt": os.path.join(PROJECT_ROOT, "checkpoints", "last.ckpt"),
    }
    _dystream_cfg = Config(config_path, override_args)

    # Instantiate model
    _dystream_model = instantiate_motion_gen(
        module_name=_dystream_cfg.model.module_name,
        class_name=_dystream_cfg.model.class_name,
        cfg=_dystream_cfg.model,
        hfstyle=False,
    )

    # Load checkpoint
    ckpt_path = _dystream_cfg.resume_ckpt
    if os.path.exists(ckpt_path):
        print(f"[DyStream] Loading checkpoint from {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        # The checkpoint stores state_dict at top level (from LightningModule)
        state_dict = checkpoint.get("state_dict", checkpoint)
        # Strip "model." prefix if from Lightning checkpoint
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_state_dict[k[len("model."):]] = v
            else:
                new_state_dict[k] = v
        _dystream_model.load_state_dict(new_state_dict, strict=False)
        print("[DyStream] Checkpoint loaded successfully.")

        # Load EMA if available
        _dystream_ema = ExponentialMovingAverage(
            _dystream_model.parameters(), decay=_dystream_cfg.model.ema_decay
        )
        if "ema_state" in checkpoint:
            _dystream_ema.load_state_dict(checkpoint["ema_state"])
            print("[DyStream] EMA state loaded.")
        if os.getenv("DYSTREAM_FOLD_EMA", "0") == "1":
            # This loader is inference-only. Apply the same EMA weights once
            # on CPU before moving the model to CUDA. A long-lived
            # average_parameters context would also retain the shadow and
            # original parameters on the GPU for the entire live session.
            _dystream_ema.copy_to(_dystream_model.parameters())
            _dystream_ema = None
            print("[DyStream] EMA folded on CPU; inference uses one weight copy.")
    else:
        print(f"[DyStream] WARNING: Checkpoint not found at {ckpt_path}")

    _dystream_model.eval()
    if os.getenv("OPENVA_MODE") == "3" and DEVICE.startswith("cuda") and _dystream_ema is None:
        from inference_memory import place_motion_for_inference
        print("[MOTION_MEMORY]", place_motion_for_inference(torch, _dystream_model, DEVICE))
    else:
        _dystream_model.to(DEVICE)

    # Noise scheduler
    _noise_scheduler = FlowMatchEulerDiscreteScheduler(
        **OmegaConf.to_container(_dystream_cfg.noise_scheduler_kwargs, resolve=True)
    )
    print("[DyStream] Motion generation model ready.")


def load_visualization_model():
    """Load the visualization model for converting motion latents to video."""
    global _vis_ctx

    if _vis_ctx is not None:
        return

    print("[Visualization] Loading visualization model...")
    config_path = os.path.join(VIS_DIR, "configs", "head_animator_best_0506.yaml")
    config = OmegaConf.load(config_path)

    # Fix relative checkpoint path
    vis_ckpt = config.resume_ckpt
    if not os.path.isabs(vis_ckpt):
        vis_ckpt = os.path.normpath(os.path.join(VIS_DIR, vis_ckpt))

    # Load vis tools' own instantiate via importlib (to avoid conflicts with
    # the project-root utils.py and the VIS_DIR utils/ package).
    _vis_utils_spec = _ilu.spec_from_file_location(
        "vis_tools_utils", os.path.join(VIS_MODEL_DIR, "utils.py")
    )
    _vis_utils_mod = _ilu.module_from_spec(_vis_utils_spec)
    _vis_utils_spec.loader.exec_module(_vis_utils_mod)
    vis_instantiate = _vis_utils_mod.instantiate

    module_cls = vis_instantiate(config.model, instantiate_module=False)
    model = module_cls(config=config)

    checkpoint = torch.load(vis_ckpt, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    cascade = os.getenv("OPENVA_MODE") == "3"
    if cascade and os.getenv("OPENVA_HD_LIA_CKPT"):
        from hd_lia import load_generator
        load_generator(model.face_generator, os.environ["OPENVA_HD_LIA_CKPT"])
    model.eval().to(DEVICE)
    if cascade:
        if os.getenv("DYSTREAM_CACHE_SPECTRAL_NORM", "1") == "1":
            from inference_memory import cache_renderer_spectral_norm
            print("[RENDER_MEMORY] spectral norm cache:", cache_renderer_spectral_norm(torch, model.face_generator))
        model.face_generator._release_render_intermediates = os.getenv("DYSTREAM_RELEASE_RENDER_INTERMEDIATES", "1") == "1"

    transform = T.Compose([
        T.Resize((512, 512)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])

    _vis_ctx = {
        "transform": transform,
        "flow_estimator": model.flow_estimator,
        "face_generator": model.face_generator,
        "face_encoder": model.face_encoder,
        "motion_encoder": model.motion_encoder,
    }
    print("[Visualization] Visualization model ready.")


def load_face_detector():
    """Load MediaPipe face detector for image preprocessing."""
    global _face_detector

    if _face_detector is not None:
        return

    print("[FaceDetector] Loading face detector...")
    # Load FaceDetector via importlib to avoid 'utils' name conflict
    _fd_spec = _ilu.spec_from_file_location(
        "vis_face_detector",
        os.path.join(VIS_DIR, "utils", "face_detector.py"),
    )
    _fd_mod = _ilu.module_from_spec(_fd_spec)
    single_gpu = bool(os.getenv("DYSTREAM_SINGLE_GPU", "").strip())
    egl_key = "__EGL_VENDOR_LIBRARY_FILENAMES"
    previous_egl = os.environ.get(egl_key)
    if single_gpu:
        # MediaPipe initializes EGL even with the CPU delegate. EGL ignores
        # CUDA_VISIBLE_DEVICES and may open GPU 0. This one-time portrait
        # preprocessing needs no graphics context; LIA rendering uses CUDA.
        os.environ[egl_key] = ""
    try:
        _fd_spec.loader.exec_module(_fd_mod)
        FaceDetector = _fd_mod.FaceDetector

        model_path = os.path.join(VIS_DIR, "utils", "face_landmarker.task")
        if not os.path.exists(model_path):
            import urllib.request
            print("[FaceDetector] Downloading face landmarker model...")
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            urllib.request.urlretrieve(url, model_path)

        _face_detector = FaceDetector(
            mediapipe_model_asset_path=model_path,
            face_detection_confidence=0.5,
            num_faces=1,
            delegate=0 if single_gpu else 1,
        )
    finally:
        if single_gpu:
            if previous_egl is None:
                os.environ.pop(egl_key, None)
            else:
                os.environ[egl_key] = previous_egl
    print("[FaceDetector] Face detector ready.")


# ────────────────────────────────────────────────────────────────────────────
# Image Processing
# ────────────────────────────────────────────────────────────────────────────

def scale_bbox(bbox, h, w, scale=1.8):
    sw = (bbox[2] - bbox[0]) / 2
    sh = (bbox[3] - bbox[1]) / 2
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    sw *= scale
    sh *= scale
    scaled = [cx - sw, cy - sh, cx + sw, cy + sh]
    scaled[0] = np.clip(scaled[0], 0, w)
    scaled[2] = np.clip(scaled[2], 0, w)
    scaled[1] = np.clip(scaled[1], 0, h)
    scaled[3] = np.clip(scaled[3], 0, h)
    return scaled


def get_mask(bbox, hd, wd, scale=1.0, return_pil=True):
    if min(bbox) < 0:
        raise Exception("Invalid mask")
    bbox = scale_bbox(bbox, hd, wd, scale=scale)
    x0, y0, x1, y1 = [int(v) for v in bbox]
    mask = np.zeros((hd, wd, 3), dtype=np.uint8)
    mask[y0:y1, x0:x1, :] = 255
    if return_pil:
        return Image.fromarray(mask)
    return mask


def generate_crop_bounding_box(h, w, center, size=512):
    half_size = size // 2
    y1 = max(center[0] - half_size, 0)
    x1 = max(center[1] - half_size, 0)
    y2 = min(center[0] + half_size, h)
    x2 = min(center[1] + half_size, w)
    return [x1, y1, x2, y2]


def crop_from_bbox(image, center, bbox, size=512):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    half_size = size // 2
    cropped = np.zeros((size, size, image.shape[2]), dtype=image.dtype)
    cropped[(y1 - (center[0] - half_size)):(y2 - (center[0] - half_size)),
            (x1 - (center[1] - half_size)):(x2 - (center[1] - half_size))] = image[y1:y2, x1:x2]
    return cropped


def process_image(image_pil, crop=True, union_bbox_scale=1.6):
    """Release MediaPipe while its thread pool is still available."""
    global _face_detector
    try:
        return _process_image(image_pil, crop, union_bbox_scale)
    finally:
        if _face_detector is not None:
            detector, _face_detector = _face_detector, None
            detector.detector.close()


def _process_image(image_pil, crop, union_bbox_scale):
    """
    Process uploaded image: face detection, crop, resize, mask, extract motion latent.
    Returns: (resized_image_pil, masked_image_pil, motion_latent_tensor)
    """
    load_face_detector()
    load_visualization_model()

    cfg_path = os.path.join(VIS_DIR, "configs", "audio_head_animator.yaml")
    cfg = OmegaConf.load(cfg_path)

    from torchvision import transforms
    pixel_transform = transforms.Compose([
        transforms.Resize(512, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.Normalize([0.5], [0.5]),
    ])
    resize_transform = transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BICUBIC)

    img = image_pil.convert("RGB")
    img_np = np.array(img)
    state = torch.get_rng_state()

    det_res = _face_detector.get_face_xy_rotation_and_keypoints(
        img_np, cfg.data.mouth_bbox_scale, cfg.data.eye_bbox_scale
    )

    if not det_res or len(det_res[6]) == 0:
        raise ValueError("No face detected. Please upload an image with a clear face.")

    person_id = 0
    mouth_bbox = np.array(det_res[6][person_id])
    eye_bbox = det_res[7][person_id]
    face_contour = np.array(det_res[8][person_id])
    left_eye_bbox = eye_bbox["left_eye"]
    right_eye_bbox = eye_bbox["right_eye"]

    if crop:
        face_bbox = det_res[5][person_id]
        x1, y1 = face_bbox[0]
        x2, y2 = face_bbox[1]
        center = [(y1 + y2) // 2, (x1 + x2) // 2]
        width = x2 - x1
        height = y2 - y1
        max_size = int(max(width, height) * union_bbox_scale)
        hd, wd = img.size[1], img.size[0]
        crop_bbox = generate_crop_bounding_box(hd, wd, center, max_size)
        img_array = np.array(img)
        cropped_img = crop_from_bbox(img_array, center, crop_bbox, size=max_size)
        img = Image.fromarray(cropped_img)

        det_res = _face_detector.get_face_xy_rotation_and_keypoints(
            cropped_img, cfg.data.mouth_bbox_scale, cfg.data.eye_bbox_scale
        )
        if not det_res or len(det_res[6]) == 0:
            raise ValueError("No face detected after cropping. Please try a different image.")
        mouth_bbox = np.array(det_res[6][person_id])
        eye_bbox = det_res[7][person_id]
        face_contour = np.array(det_res[8][person_id])
        left_eye_bbox = eye_bbox["left_eye"]
        right_eye_bbox = eye_bbox["right_eye"]

    def augmentation(images, transform, state=None):
        if state is not None:
            torch.set_rng_state(state)
        if isinstance(images, list):
            transformed = [transforms.functional.to_tensor(img_item) for img_item in images]
            return transform(torch.stack(transformed, dim=0))
        return transform(transforms.functional.to_tensor(images))

    pixel_values_ref = augmentation([img], pixel_transform, state)
    pixel_values_ref = (pixel_values_ref + 1) / 2
    new_hd, new_wd = img.size[1], img.size[0]

    mouth_mask = resize_transform(get_mask(mouth_bbox, new_hd, new_wd, scale=1.0))
    left_eye_mask = resize_transform(get_mask(left_eye_bbox, new_hd, new_wd, scale=1.0))
    right_eye_mask = resize_transform(get_mask(right_eye_bbox, new_hd, new_wd, scale=1.0))
    face_contour_resized = resize_transform(Image.fromarray(face_contour))

    eye_mask = np.bitwise_or(np.array(left_eye_mask), np.array(right_eye_mask))
    combined_mask = np.bitwise_or(eye_mask, np.array(mouth_mask))

    combined_mask_tensor = torch.from_numpy(combined_mask / 255.0).permute(2, 0, 1).unsqueeze(0)
    face_contour_tensor = torch.from_numpy(np.array(face_contour_resized) / 255.0).permute(2, 0, 1).unsqueeze(0)

    masked_ref = pixel_values_ref * combined_mask_tensor + face_contour_tensor * (1 - combined_mask_tensor)
    masked_ref = masked_ref.clamp(0, 1)

    # Convert to PIL
    resized_np = (pixel_values_ref.squeeze(0).permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
    masked_np = (masked_ref.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    resized_pil = Image.fromarray(resized_np)
    masked_pil = Image.fromarray(masked_np)

    # Extract motion latent using motion encoder
    # NOTE: main.py passes the RESIZED (clean) image to img_to_latent.py, NOT the masked one.
    #       See main.py _get_latent line 438-441: ori_resize_abs is _resize.png
    vis_transform = _vis_ctx["transform"]
    resized_img_tensor = vis_transform(resized_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        motion_latent = _vis_ctx["motion_encoder"](resized_img_tensor)[0]  # [1, 512]

    return resized_pil, masked_pil, motion_latent.cpu()


# ────────────────────────────────────────────────────────────────────────────
# Motion Latent to Video
# ────────────────────────────────────────────────────────────────────────────

def latents_to_video_frames(motion_latents, ref_image_pil):
    """Convert motion latents to video frames using the visualization model."""
    load_visualization_model()

    transform = _vis_ctx["transform"]
    face_encoder = _vis_ctx["face_encoder"]
    flow_estimator = _vis_ctx["flow_estimator"]
    face_generator = _vis_ctx["face_generator"]

    ref_img_tensor = transform(ref_image_pil.convert("RGB")).unsqueeze(0).to(DEVICE)

    # motion_latents: [1, T, 512] or [T, 512]
    if motion_latents.dim() == 3:
        motion_latents = motion_latents.squeeze(0)
    motion_latents = motion_latents.to(DEVICE).float()
    num_frames = motion_latents.shape[0]

    with torch.no_grad():
        face_feat = face_encoder(ref_img_tensor)
        recon_list = []
        for i in range(num_frames):
            tgt = flow_estimator(motion_latents[0:1], motion_latents[i:i + 1])
            recon_list.append(face_generator(tgt, face_feat))

    recon = torch.cat(recon_list, dim=0)
    video_np = recon.permute(0, 2, 3, 1).cpu().numpy()
    video_np = np.clip((video_np + 1) / 2 * 255, 0, 255).astype("uint8")
    return video_np
