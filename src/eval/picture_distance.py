"""M3 stage-2 picture distance: PSNR and LPIPS (AlexNet) between generated and true uint8 frames (N,64,64,3)."""
from __future__ import annotations

import os

import numpy as np

PSNR_CAP = 100.0


def psnr(gen: np.ndarray, true: np.ndarray) -> np.ndarray:
    """(N,) float32 dB, capped at 100 (identical frames)."""
    g = np.asarray(gen, np.float64)
    t = np.asarray(true, np.float64)
    mse = ((g - t) ** 2).reshape(len(g), -1).mean(1)
    with np.errstate(divide="ignore"):
        v = 10.0 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12))
    return np.minimum(v, PSNR_CAP).astype(np.float32)


class Lpips:
    """lpips==0.1.4 AlexNet. Loads the package's linear weights with weights_only=False (torch>=2.6 default breaks lpips.LPIPS(net='alex'))."""

    def __init__(self, device: str = "auto"):
        import lpips
        import torch
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        m = lpips.LPIPS(net="alex", pretrained=False, verbose=False)
        before = [p.detach().clone() for p in m.lins.parameters()]
        path = os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", "alex.pth")
        sd = torch.load(path, map_location="cpu", weights_only=False)
        m.load_state_dict(sd, strict=False)
        assert any(not torch.equal(a, b) for a, b in zip(before, m.lins.parameters())), "lpips linear weights not loaded"
        self.model = m.to(device).eval()

    def __call__(self, gen: np.ndarray, true: np.ndarray, batch: int = 256) -> np.ndarray:
        import torch
        n = len(gen)
        out = np.zeros(n, np.float32)

        def prep(a):
            x = torch.from_numpy(np.ascontiguousarray(a)).to(self.device).permute(0, 3, 1, 2).float()
            return x / 127.5 - 1.0

        with torch.no_grad():
            for i in range(0, n, batch):
                d = self.model(prep(gen[i:i + batch]), prep(true[i:i + batch]))
                out[i:i + batch] = d.reshape(-1).float().cpu().numpy()
        return out


_CACHE: dict = {}


def distance(gen: np.ndarray, true: np.ndarray, lp: Lpips | None = None, batch: int = 256) -> dict:
    if lp is None:
        lp = _CACHE.get("lp") or _CACHE.setdefault("lp", Lpips())
    return dict(psnr=psnr(gen, true), lpips=lp(gen, true, batch))
