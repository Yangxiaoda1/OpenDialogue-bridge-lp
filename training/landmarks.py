import numpy as np


def setup(p):
    global model, mediapipe
    import mediapipe
    from mediapipe.tasks.python import vision, BaseOptions

    model = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(p)), num_faces=1
        )
    )


def region(frame):
    faces = model.detect(
        mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=frame)
    ).face_landmarks
    if not faces:
        return np.full(20, np.nan, np.float32)
    p = np.array([(v.x, v.y) for v in faces[0]], dtype=np.float32)

    def box(q, pad, ratio):
        lo, hi = q.min(0), q.max(0)
        w = max(hi[0] - lo[0], (hi[1] - lo[1]) * ratio, 0.025) * pad
        return [*(lo + hi) * 0.5, w, w / ratio]

    def d(a, b):
        return np.linalg.norm(p[a] - p[b])

    gap = d(13, 14) / max(d(33, 263), 0.01)
    left = (d(160, 144) + d(158, 153)) / (2 * max(d(33, 133), 0.01))
    right = (d(385, 380) + d(387, 373)) / (2 * max(d(362, 263), 0.01))
    return np.asarray(
        [
            *box(p[:468], 1.08, 1),
            *box(p[[61, 291, 0, 17, 13, 14]], 1.35, 4 / 3),
            *box(p[[33, 133, 159, 145]], 1.65, 1.5),
            *box(p[[362, 263, 386, 374]], 1.65, 1.5),
            gap,
            left,
            right,
            1.0,
        ],
        dtype=np.float32,
    )


def detect(frames):
    a = np.stack([region(x) for x in frames])
    good = np.where(np.isfinite(a).all(1))[0]
    if len(good) == 0:
        a[:] = [
            0.5,
            0.5,
            0.8,
            0.8,
            0.5,
            0.66,
            0.33,
            0.25,
            0.39,
            0.42,
            0.2,
            0.14,
            0.61,
            0.42,
            0.2,
            0.14,
            0,
            0,
            0,
            0,
        ]
    elif len(good) != len(a):
        a[:, -1] = 0
        a[good, -1] = 1
        for j in range(19):
            a[:, j] = np.interp(np.arange(len(a)), good, a[good, j])
    return a
