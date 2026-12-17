import math
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from get_transform import JPEGCompress, IMAGENET_MEAN, IMAGENET_STD


class HFImageDataset(Dataset):
    """Pre-processes and caches images/tensors in RAM once at startup
    for binary classification: 0 = Real (nature), 1 = Target AI Generator."""

    def __init__(self, hf_dataset, target_gen_idx, label_col="generator", prep_transform=None, transform=None):
        self.transform = transform
        self.cache = []

        for item in hf_dataset:
            raw_label = item[label_col]
            label = 0 if raw_label == 0 else 1
            img = item["image"].convert("RGB")
            if prep_transform is not None:
                img = prep_transform(img)
            self.cache.append((img, label))

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, idx):
        img, label = self.cache[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class GPUCachedDataset:
    """Pre-processes images ONCE and caches (N, 3, 128, 128) uint8 tensors directly in GPU VRAM."""

    def __init__(self, hf_dataset, target_gen_idx, device, label_col="generator", jpeg_qf=96):
        self.device = device
        jpeg_op = JPEGCompress(jpeg_qf) if jpeg_qf is not None else None

        imgs, labels = [], []
        for item in hf_dataset:
            raw_label = item[label_col]
            labels.append(0 if raw_label == 0 else 1)

            img = item["image"].convert("RGB")
            img = TF.resize(img, 128)
            if jpeg_op is not None:
                img = jpeg_op(img)
            # CenterCrop guarantees uniform (3, 128, 128) shape for rectangular images before stacking
            img = TF.center_crop(img, [128, 128])
            imgs.append(TF.pil_to_tensor(img))  # uint8 (3, 128, 128)

        self.x = torch.stack(imgs).to(device, non_blocking=True)
        self.y = torch.tensor(labels, dtype=torch.long, device=device)

    def __len__(self):
        return self.x.size(0)


class GPUBatchLoader:
    """Drop-in DataLoader replacement that slices, augments, and normalizes batches directly on GPU."""

    def __init__(self, gpu_dataset, batch_size, train=False, channels_last=True):
        self.dataset = gpu_dataset
        self.batch_size = batch_size
        self.train = train
        self.channels_last = channels_last and (gpu_dataset.device.type == "cuda")
        self.device = gpu_dataset.device

        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        n = len(self.dataset)
        indices = torch.randperm(n, device=self.device) if self.train else torch.arange(n, device=self.device)

        for start in range(0, n, self.batch_size):
            batch_idx = indices[start:start + self.batch_size]
            xb = self.dataset.x[batch_idx].to(dtype=torch.float32).div_(255.0)

            if self.train:
                flip_mask = torch.rand(xb.size(0), 1, 1, 1, device=self.device) < 0.5
                xb = torch.where(flip_mask, torch.flip(xb, dims=[3]), xb)

            xb = (xb - self.mean) / self.std
            if self.channels_last:
                xb = xb.to(memory_format=torch.channels_last)

            yield xb, self.dataset.y[batch_idx]