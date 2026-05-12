import os
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image

from torchvision import transforms

class PadChestMultiLabelDataset(Dataset):
    def __init__(self, df, base_path, labels, processor):
        """
        Parameters:
        - df: DataFrame with 'image_id' in index or column, and multi-hot label columns
        - base_path: path to image directory
        - labels: list of all label column names (multi-label)
        - processor: HuggingFace or MedCLIP processor
        """
        self.df = df
        self.base_path = base_path
        self.labels = labels
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = row.name if self.df.index.name == "image_id" else row["image_id"]
        img_path = os.path.join(self.base_path, image_id)

        img = Image.open(img_path)
        if img.mode != "RGB":
            img = img.convert("RGB")

        img_tensor = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        label_tensor = torch.tensor(row[self.labels].values.astype(np.float32))

        return {
            "image": img_tensor,
            "labels": label_tensor,
            "image_id": image_id
        }

class PadChestMultiLabelDatasetMedCLIP(Dataset):
    def __init__(self, df, base_path, labels, processor=None):
        self.df = df
        self.base_path = base_path
        self.labels = labels

        IMG_SIZE = 224
        IMG_MEAN = 0.5862785803043838
        IMG_STD = 0.27950088968644304

        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[IMG_MEAN], std=[IMG_STD])
        ])

    def _pad_img(self, img, min_size=224, fill_color=0):
        x, y = img.size
        size = max(min_size, x, y)
        new_im = Image.new('L', (size, size), fill_color)
        new_im.paste(img, (int((size - x) / 2), int((size - y) / 2)))
        return new_im

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = row.name if self.df.index.name == "image_id" else row["image_id"]
        img_path = os.path.join(self.base_path, image_id)

        img = Image.open(img_path)
        if img.mode != "L":
            img = img.convert("L")

        img = self._pad_img(img)
        img_tensor = self.transform(img)

        if img_tensor.shape[0] == 1:
            img_tensor = img_tensor.repeat(3, 1, 1)

        label_tensor = torch.tensor(row[self.labels].values.astype(np.float32))

        return {
            "image": img_tensor,
            "labels": label_tensor,
            "image_id": image_id
        }

def load_downscale(path, max_px=1024):
    """Load and downscale image for visualization."""
    im = Image.open(path).convert("L")
    w, h = im.size
    scale = max(w, h) / max_px
    if scale > 1:
        im = im.resize((int(w/scale), int(h/scale)), Image.LANCZOS)
    return im

class PadChestMultiLabelDatasetOpenCLIP:
    """Dataset wrapper for OpenCLIP preprocessing"""
    def __init__(self, df, base_path, labels, preprocess):
        self.df = df
        self.base_path = base_path
        self.labels = labels
        self.preprocess = preprocess

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        from PIL import Image
        import numpy as np
        
        row = self.df.iloc[idx]
        image_id = row.name if self.df.index.name == "image_id" else row["image_id"]
        img_path = os.path.join(self.base_path, image_id)

        img = Image.open(img_path)
        if img.mode != "RGB":
            img = img.convert("RGB")

        img_tensor = self.preprocess(img)
        label_tensor = torch.tensor(row[self.labels].values.astype(np.float32))

        return {
            "image": img_tensor,
            "labels": label_tensor,
            "image_id": image_id
        }
