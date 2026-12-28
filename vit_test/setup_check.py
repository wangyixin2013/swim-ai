"""Install only missing dependencies. Never request another PyTorch build."""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path
import torch, torchvision

print(
    "Using",
    sys.executable,
    "Torch",
    torch.__version__,
    "CUDA available:",
    torch.cuda.is_available(),
)
packages = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "imageio_ffmpeg": "imageio-ffmpeg",
    "ultralytics": "ultralytics==8.3.230",
    "einops": "einops",
}
missing = [p for key, p in packages.items() if importlib.util.find_spec(key) is None]
if missing:
    with tempfile.TemporaryDirectory() as tmp:
        c = Path(tmp) / "keep.txt"
        c.write_text(
            f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n"
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-c", str(c), *missing], check=True
        )
print("Ready. Run python run.py --example")
