import cv2
import numpy as np

COCO = "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle".split()
SIDE = "head shoulder elbow wrist hip knee ankle".split()


def create(key, device):
    if key == "mp":
        import mediapipe as mp

        v = mp.tasks.vision
        detector = v.PoseLandmarker.create_from_options(
            v.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path="full.task"),
                running_mode=v.RunningMode.IMAGE,
            )
        )

        def detect(im):
            h, w = im.shape[:2]
            result = detector.detect(
                mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB),
                )
            )
            if not result.pose_landmarks:
                return None
            pts = np.array(
                [[p.x * w, p.y * h, p.visibility] for p in result.pose_landmarks[0]]
            )
            return pts[[0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]]

        print("MediaPipe CPU")
        return detect, detector.close
    if key == "vit":
        if device != "cpu":
            import torch  # noqa: F401  Load CUDA libraries before ONNX Runtime.
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        session = ort.InferenceSession(
            "swim.onnx", sess_options=opts, providers=providers
        )
        print("ViTPose", session.get_providers())
        if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError("CUDA unavailable for ViTPose. Try --device auto.")
        inp = session.get_inputs()[0]

        def detect(im):
            h, w = im.shape[:2]
            scale = min(192 / w, 256 / h)
            mat = np.float32(
                [[scale, 0, 96 - w * scale / 2], [0, scale, 128 - h * scale / 2]]
            )
            z = cv2.warpAffine(im, mat, (192, 256))
            tensor = (
                (z[:, :, ::-1] / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            ).transpose(2, 0, 1)[None]
            heat = session.run(None, {inp.name: tensor.astype(np.float32)})[0][0]
            joints = []
            for a in heat:
                y, x = np.unravel_index(a.argmax(), a.shape)
                dx = (
                    0.25 * np.sign(a[y, x + 1] - a[y, x - 1])
                    if 0 < x < a.shape[1] - 1
                    else 0
                )
                dy = (
                    0.25 * np.sign(a[y + 1, x] - a[y - 1, x])
                    if 0 < y < a.shape[0] - 1
                    else 0
                )
                joints.append(
                    [
                        ((x + dx) * 4 - mat[0, 2]) / scale,
                        ((y + dy) * 4 - mat[1, 2]) / scale,
                        a[y, x],
                    ]
                )
            return np.array(joints)

        return detect, lambda: None
    return yolo(device)


def yolo(device):
    import torch
    import torch.nn as nn
    import ultralytics.nn.modules as M
    from ultralytics.nn.tasks import PoseModel
    from ultralytics.nn.modules import block
    import cv2
    import numpy as np

    types = (
        [PoseModel, torch.Size, set]
        + [
            getattr(nn, x)
            for x in "ModuleList SiLU Conv2d BatchNorm2d Upsample MaxPool2d Identity Sequential".split()
        ]
        + [
            getattr(M, x, None) or getattr(block, x)
            for x in "Conv Bottleneck Pose C3k2 C2PSA Attention DFL C3k DWConv PSABlock Concat SPPF".split()
        ]
    )
    with torch.serialization.safe_globals(types):
        obj = torch.load("swim.pt", map_location="cpu", weights_only=True)
    model = obj["model"].float().eval()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print("YOLO", device)
    model.to(device).fuse(verbose=False)

    @torch.inference_mode()
    def detect(im):
        h, w = im.shape[:2]
        s = 192 / max(h, w)
        rw, rh = max(1, round(w * s)), max(1, round(h * s))
        xpad, ypad = (-rw) % 32, (-rh) % 32
        z = np.pad(
            cv2.resize(im, (rw, rh))[:, :, ::-1],
            ((ypad // 2, ypad - ypad // 2), (xpad // 2, xpad - xpad // 2), (0, 0)),
            constant_values=114,
        )
        t = torch.from_numpy(z).permute(2, 0, 1)[None].to(device).float() / 255
        out = model(t)[0]
        best = out[0, :, out[0, 4].argmax()].cpu().numpy().copy()
        if best[4] < 0.25:
            return None
        p = best[5:].reshape(-1, 3)
        p[:, 0] = (p[:, 0] - xpad // 2) * w / rw
        p[:, 1] = (p[:, 1] - ypad // 2) * h / rh
        return p

    return detect, lambda: None
