"""Ink readers with a flat output trained with the organisers' ink-detection code (Reader V3, V4, Argus V3, Rectina m6),
run on layers that already lie on the graphics card. Input prepared as `koine_machines.inference.infer` does it."""
import contextlib
import io
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

DEPTH = 17


def robust_values(count):
    """count: how many voxels of a tile have each of the 256 greys -> the value each grey takes under the organisers'
    `tifxyz_robust` scaling (cut at the 1st and 99th percentile, less the median, over 1.4826 x the median deviation).
    From the counts, so that the card never has to sort."""
    n, grey, total = int(count.sum()), np.arange(256.), np.cumsum(count)

    def percentile(q):
        r = q / 100 * (n - 1)
        a = int(np.floor(r))
        x, y = (grey[np.searchsorted(total, i, side='right')] for i in (a, min(a + 1, n - 1)))
        return float(np.float32(x + (y - x) * (r - a)))

    def median(value, order):
        run = np.cumsum(count[order])
        return sum(value[order][np.searchsorted(run, i, side='right')] for i in ((n - 1) // 2, n // 2)) / 2
    low, high = percentile(1), percentile(99)
    cut = np.clip(grey, low, high)
    middle = median(cut, np.arange(256))
    away = np.abs(cut - middle)
    scale = 1.4826 * median(away, np.argsort(away, kind='stable'))
    if scale < 1e-6:
        mean = (count * grey).sum() / n
        spread = np.sqrt((count * (grey - mean) ** 2).sum() / n)
        scale = spread if spread >= 1e-6 else max((high - low) / 2, 0) or 1.
        scale = scale if scale >= 1e-6 else 1.
    return ((cut - middle) / scale).astype(np.float32)


def starts(size, tile, step):
    if size <= tile:
        return [0]
    at = list(range(0, size - tile + 1, step))
    return at + ([size - tile] if at[-1] != size - tile else [])


class Reader:
    def __init__(self, weights, villa, device, batch=8):
        """weights: a checkpoint of the ink-detection code; villa: a checkout of ScrollPrize/villa that can build it"""
        if not (Path(villa) / 'ink-detection/koine_machines/inference/infer.py').is_file():
            raise SystemExit(f'{villa} is not ScrollPrize/villa at 47a9c37 (example.sh makes that checkout)')
        for part in ('vesuvius/src', 'ink-detection'):
            sys.path.insert(0, str(Path(villa) / part))
        logging.disable(logging.WARNING)
        from koine_machines.inference import infer
        saved = infer.load_checkpoint_payload(Path(weights))
        self.tile = infer.roi_size_from_config(saved['config'])
        kind = infer.inference_preprocessing_from_config(saved['config'])
        if kind != 'tifxyz_robust':
            raise ValueError(f'this checkpoint wants the {kind} scaling, which is not built in')
        with contextlib.redirect_stdout(io.StringIO()):      # it lists the whole network
            net = infer.build_repo_training_model_bundle(saved, Path(weights)).model
        self.net = net.eval().to(device)
        self.device, self.batch = device, batch
        edge = torch.hann_window(self.tile, periodic=False)
        edge = torch.outer(edge, edge)
        self.weight = (edge / edge.max()).clamp(min=1e-3).to(device)

    @torch.inference_mode()
    def read(self, layers, mask, step=None):
        """layers: uint8 (17, H, W), in the order of the published surface volumes; mask (H, W) -> ink, 0 to 1"""
        t, (h, w) = self.tile, mask.shape
        pad = (0, max(t - w, 0), 0, max(t - h, 0))
        layers, sheet = torch.nn.functional.pad(layers, pad), torch.nn.functional.pad(mask, pad)
        total, weight = torch.zeros_like(sheet, dtype=torch.float32), torch.zeros_like(sheet, dtype=torch.float32)
        step = step or t // 2
        at = [(y, x) for y in starts(sheet.shape[0], t, step) for x in starts(sheet.shape[1], t, step)
              if sheet[y:y + t, x:x + t].any()]
        cuda = torch.device(self.device).type == 'cuda'
        for i in tqdm(range(0, len(at), self.batch), 'read', leave=False, disable=None):
            some = at[i:i + self.batch]
            tiles = torch.stack([layers[:, y:y + t, x:x + t] for y, x in some]).long()
            tiles += 256 * torch.arange(len(some), device=self.device)[:, None, None, None]
            count = torch.bincount(tiles.reshape(-1), minlength=256 * len(some)).reshape(-1, 256).cpu().numpy()
            values = torch.from_numpy(np.stack([robust_values(c) for c in count])).to(self.device).reshape(-1)
            with torch.autocast('cuda' if cuda else 'cpu', enabled=cuda):            # half precision on a card only
                out = self.net(values[tiles][:, None])
            out = (out[0] if isinstance(out, (list, tuple)) else out).float().sigmoid()[:, 0]
            for (y, x), ink in zip(some, out):
                total[y:y + t, x:x + t] += ink * self.weight
                weight[y:y + t, x:x + t] += self.weight
        return (total / weight.clamp(min=1e-9))[:h, :w] * mask
