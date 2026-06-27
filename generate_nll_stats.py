import os
import glob
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as transforms

from model import Glow
from datasets import preprocess

def get_image_paths(image_dir):
    return glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png"))

def load_model(model_path, image_dir):
    device = torch.device("cpu")
    model_data = torch.load(model_path, map_location=device)
    config = model_data['config']
    image_shape = (config['image_size'], config['image_size'], 3)
    model = Glow(
        image_shape,
        config['hidden_channels'],
        config['K'],
        config['L'],
        config.get('actnorm_scale', 1.0),
        config.get('flow_permutation', 'invconv'),
        config.get('flow_coupling', 'additive'),
        config.get('LU_decomposed', False),
        1,
        config.get('learn_top', False),
        False
    )
    state_dict = model_data['model_state_dict']
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    # ActNorm initialization with a few real images
    image_paths = get_image_paths(image_dir)
    transform = transforms.Compose([
        transforms.Resize((config['image_size'], config['image_size'])),
        transforms.ToTensor(),
        preprocess
    ])
    init_imgs = []
    for path in image_paths[:4]:
        img = Image.open(path).convert('RGB')
        img_tensor = transform(img)
        init_imgs.append(img_tensor)
    if init_imgs:
        batch = torch.stack(init_imgs).to(device)
        with torch.no_grad():
            model.train()
            _ = model(batch, y_onehot=None)
            model.eval()
    return model, transform

def compute_nll(model, transform, image_path, device):
    try:
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            z, nll, _ = model(img_tensor, y_onehot=None)
            return nll.item()
    except Exception as e:
        return np.nan

def main():
    # User input (edit these as needed)
    image_dir = r"D:\0_real\0_real"
    model_path = r"output_production/fold_1/inference_model.pth"
    output_csv = "nll_stats.csv"
    
    # Get image paths
    image_paths = get_image_paths(image_dir)
    if not image_paths:
        print("No images found in directory!")
        return
    
    # Load model and transform
    model, transform = load_model(model_path, image_dir)
    device = torch.device("cpu")
    
    # Compute NLLs
    results = []
    for img_path in tqdm(image_paths, desc="Computing NLLs"):
        nll = compute_nll(model, transform, img_path, device)
        results.append({"filename": os.path.basename(img_path), "nll": nll})
    
    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"Saved NLL stats to {output_csv}")
    
    # Print statistics
    valid_nlls = df['nll'].dropna()
    print(f"Mean NLL: {valid_nlls.mean():.3f}")
    print(f"Std NLL: {valid_nlls.std():.3f}")
    print(f"Min NLL: {valid_nlls.min():.3f}")
    print(f"Max NLL: {valid_nlls.max():.3f}")
    print(f"Median NLL: {valid_nlls.median():.3f}")

if __name__ == "__main__":
    main()