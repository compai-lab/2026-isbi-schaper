import os
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor
from tqdm import tqdm
import numpy as np
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed


def process_row(row, processor, images_dir, output_dir):
    image_id = row["image_id"]
    image_path = os.path.join(images_dir, image_id)
    output_path = os.path.join(output_dir, image_id + ".pt")

    if os.path.exists(output_path):
        return

    try:
        img = Image.open(image_path)

        if img.mode == "I":
            img_array = np.array(img)
            img_array = (
                (img_array - img_array.min())
                / (img_array.max() - img_array.min() + 1e-10)
                * 255
            ).astype(np.uint8)
            img = Image.fromarray(img_array)

        img = img.convert("RGB")
        processed = processor(images=img, return_tensors="pt")
        tensor = processed["pixel_values"].squeeze(0)
        torch.save(tensor, output_path)
    except Exception as e:
        print(f"Failed to process {image_id}: {e}")


def preprocess_images_parallel(df, images_dir, output_dir, processor, num_workers=8):
    os.makedirs(output_dir, exist_ok=True)
    df = df.drop_duplicates(subset=["image_id"])
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(process_row, row, processor, images_dir, output_dir)
            for _, row in df.iterrows()
        ]
        for _ in tqdm(as_completed(futures), total=len(futures)):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", help="Optional CSV with image_id column")
    parser.add_argument("--images_dir", required=True, help="Raw images directory")
    parser.add_argument("--output_dir", required=True, help="Where to store .pt files")
    parser.add_argument(
        "--base_checkpoint",
        default="openai/clip-vit-base-patch32",
        help="CLIP processor checkpoint",
    )
    parser.add_argument("--num_workers", default=8, type=int)
    args = parser.parse_args()

    if args.data_file:
        df = pd.read_csv(args.data_file)
    else:
        # Automatically gather all valid image files in the directory
        valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        image_ids = [
            f for f in os.listdir(args.images_dir)
            if f.lower().endswith(valid_exts) and os.path.isfile(os.path.join(args.images_dir, f))
        ]
        df = pd.DataFrame({"image_id": image_ids})

    if args.data_file:
        print(f"Using image list from CSV: {args.data_file}")
    else:
        print(f"No CSV provided — processing all images in: {args.images_dir}")

    processor = AutoProcessor.from_pretrained(args.base_checkpoint)

    preprocess_images_parallel(
        df, args.images_dir, args.output_dir, processor, args.num_workers
    )