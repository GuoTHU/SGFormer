"""Cache validation patches and gather training patches from a shifted grid each epoch."""

import random

import torch
from torch.utils.data import DataLoader, default_collate


class CachedBatches:
    """Gather the fixed validation set once and reuse it on the selected device."""

    def __init__(self, dataset, batch_size, device):
        self.data = [x.to(device) for x in default_collate(list(dataset))]
        self.indices = DataLoader(range(len(dataset)), batch_size=batch_size)

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        for indices in self.indices:
            yield [x.index_select(0, indices.to(x.device)) for x in self.data]


def transform_square(batch, code):
    """Apply matching transposes and flips to square patches. Q = (cos 2θ, sin 2θ) · heat."""
    transpose, flip_y, flip_x = code
    out = []
    for x in batch:
        if transpose:
            x = x.transpose(1, 2)
        dims = [i for i, flag in enumerate((flip_y, flip_x), 1) if flag]
        if dims:
            x = x.flip(dims)
        out.append(x.contiguous())
    qx, qy = out[1].chunk(2, dim=-1)
    out[1] = torch.cat((-qx if transpose else qx, -qy if flip_y != flip_x else qy), dim=-1)
    return out


def _window_views(arr, side, device):
    """Keep center indices in the first two dimensions and create windows as views."""
    r = side // 2
    img = arr.to(device)
    padding = (0, 0) * (img.ndim - 2) + (r, r, r, r)
    padded = torch.nn.functional.pad(img, padding)
    view = padded.unfold(0, side, 1).unfold(1, side, 1)
    return view.movedim(2, -1) if img.ndim == 3 else view


def _paired(features, a, b):
    return torch.cat((torch.as_tensor(features[a]), torch.as_tensor(features[b])), dim=-1)


class PhaseBatches:
    """Shift all images by the same grid offset each epoch and pool their centers."""

    def __init__(self, patches, epoch_size, batch_size, device, phase_seed, *,
                 mix=None, square_seed=None, jitter=0.0):
        self.epoch_size = epoch_size
        self.indices = DataLoader(range(epoch_size), batch_size=batch_size, shuffle=True)
        self.mix = mix
        self.square_rng = random.Random(square_seed) if square_seed is not None else None
        self.jitter = jitter
        patch = patches.patch_cfg
        step, out = patch["sample_step"], patch["out_size"]
        rng = random.Random(phase_seed)
        self.offsets = [(dy, dx) for dy in range(step) for dx in range(step)]
        rng.shuffle(self.offsets)
        self.phase = 0
        self.per_case = []
        for index, case in enumerate(patches.cases.values()):
            f = case["features"]
            valid = torch.as_tensor(case["mask"])
            label = torch.as_tensor(case["label"]).masked_fill(~valid, 0)
            views = [_window_views(_paired(f, "lambda1", "lambda2"), patch["d_lambda"], device),
                     _window_views(_paired(f, "qx", "qy"), patch["d_q"], device)]
            views.extend([_window_views(label, out, device), _window_views(valid, out, device)])
            roi = torch.as_tensor(case.get("sampling_roi", case["mask"]))
            centers = []
            for dy, dx in self.offsets:
                y, x = torch.where(roi[dy::step, dx::step])
                y, x = y*step + dy, x*step + dx
                keep = views[-1][y.to(device), x.to(device)].flatten(1).any(1).cpu()
                picked = torch.stack((y[keep], x[keep]), dim=1).to(device)
                centers.append(torch.cat((torch.full((len(picked), 1), index, device=device, dtype=picked.dtype),
                                          picked), dim=1))
            self.per_case.append((views, centers))
        if any(not any(len(c[i]) for _, c in self.per_case) for i in range(len(self.offsets))):
            raise ValueError("No valid training samples at one or more grid origins")
        self.generator = torch.Generator(device=device).manual_seed(phase_seed)

    def __len__(self):
        return len(self.indices)

    def _sample_grid(self):
        phase = self.phase % len(self.offsets)
        self.phase += 1
        centers = torch.cat([group[phase] for _, group in self.per_case])
        n = min(len(centers), self.epoch_size)
        idx = torch.randperm(len(centers), generator=self.generator, device=centers.device)[:n]
        picked = centers[idx]
        template = self.per_case[0][0]
        samples = []
        for k in range(len(template)):
            page = torch.empty((n,) + template[k].shape[2:], dtype=template[k].dtype, device=picked.device)
            for i, (views, _) in enumerate(self.per_case):
                rows = torch.nonzero(picked[:, 0] == i).squeeze(1)
                if len(rows):
                    page[rows] = views[k][picked[rows, 1], picked[rows, 2]]
            samples.append(page.contiguous())
        if n < self.epoch_size:
            extra = torch.randint(n, (self.epoch_size-n,), generator=self.generator, device=centers.device)
            samples = [torch.cat([a, a[extra]]) for a in samples]
        return samples

    def __iter__(self):
        samples = self._sample_grid()
        for indices in self.indices:
            batch = [x.index_select(0, indices.to(x.device)) for x in samples]
            if self.mix is not None:
                batch = self.mix(batch, samples)
            if self.square_rng:
                batch = transform_square(batch, [self.square_rng.getrandbits(1) for _ in range(3)])
            if self.jitter:
                factor = batch[0].new_empty(len(indices), 1, 1, 1)
                batch[0] = batch[0] * factor.uniform_(1 - self.jitter, 1 + self.jitter)
            yield batch
