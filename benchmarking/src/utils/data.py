import os
from typing import Any, Dict, Sequence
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

class PadChestMultiLabelDatasetMedSigLIP(Dataset):
    """
    PadChest → MedSigLIP lightning-friendly dataset.

    Args
    ----
    df          : pd.DataFrame – must contain an `image_id` column (or index)   
    img_dir     : Path to directory that holds the image files                  
    label_cols  : list[str] – column names carrying the multi-hot labels       
    processor   : Hugging Face AutoProcessor loaded from 'google/medsiglip-448'
    fast_resize : bool – if True, run a deterministic bilinear resize to 448²
    """

    def __init__(
        self,
        df,
        img_dir: str,
        label_cols: Sequence[str],
        processor,
        fast_resize: bool = False,
    ):
        self.df          = df.reset_index(drop=False)
        self.img_dir     = img_dir
        self.label_cols  = list(label_cols)
        self.processor   = processor
        self.fast_resize = fast_resize

    # --------------------------------------------------------------------- #
    def _load_image(self, image_id: str) -> Image.Image:
        img = Image.open(os.path.join(self.img_dir, image_id))
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Optional: reproduce Big-Vision’s tf.image.resize → antialias = False
        if self.fast_resize:
            img = img.resize((448, 448), resample=Image.BILINEAR)

        return img

    # --------------------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row       = self.df.iloc[idx]
        image_id  = row["image_id"] if "image_id" in row else row.name
        img       = self._load_image(image_id)

        # Hugging Face processor handles final 448² crop / norm for MedSigLIP
        pixel_values = self.processor(images=img,
                                      return_tensors="pt").pixel_values.squeeze(0)

        labels = torch.tensor(row[self.label_cols].to_numpy(dtype=np.float32), dtype=torch.float32)

        return {
            "image": pixel_values,   # (3, 448, 448) float32
            "labels":       labels,         # multi-hot float32
            "image_id":     image_id,
        }