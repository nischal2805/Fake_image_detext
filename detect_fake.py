import torch
import json
import os
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from model import Glow
from datasets import preprocess

def load_trained_model(model_path, hparams_path, device):
    """Load trained Glow model"""
    with open(hparams_path) as f:
        hparams = json.load(f)
    
    # Reconstruct image shape
    image_shape = (hparams['image_size'], hparams['image_size'], 3)
    num_classes = 1
    
    model = Glow(
        image_shape, hparams['hidden_channels'], hparams['K'], hparams['L'], 
        hparams['actnorm_scale'], hparams['flow_permutation'], 
        hparams['flow_coupling'], hparams['LU_decomposed'], 
        num_classes, hparams['learn_top'], hparams['y_condition']
    )
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    return model, hparams

def compute_nll_score(model, image_tensor, device):
    """Compute NLL score for a single image"""
    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(device)  # Add batch dimension
        z, nll, _ = model(image_tensor, y_onehot=None)
        return nll.item()

def detect_fake_images(model, hparams, test_folder, device, threshold=None):
    """
    Detect fake images in a folder
    Returns: list of (filename, nll_score, is_fake_prediction)
    """
    transform = transforms.Compose([
        transforms.Resize((hparams['image_size'], hparams['image_size'])),
        transforms.ToTensor(),
        preprocess
    ])
    
    results = []
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    
    for filename in os.listdir(test_folder):
        if filename.lower().endswith(valid_extensions):
            try:
                image_path = os.path.join(test_folder, filename)
                image = Image.open(image_path).convert('RGB')
                image_tensor = transform(image)
                
                nll_score = compute_nll_score(model, image_tensor, device)
                
                # If threshold is provided, make prediction
                is_fake = None
                if threshold is not None:
                    is_fake = nll_score > threshold
                
                results.append((filename, nll_score, is_fake))
                print(f"{filename}: NLL = {nll_score:.4f}")
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")
    
    return results

def find_optimal_threshold(real_scores, fake_scores):
    """Find optimal threshold for classification"""
    all_scores = real_scores + fake_scores
    all_labels = [0] * len(real_scores) + [1] * len(fake_scores)  # 0=real, 1=fake
    
    thresholds = np.linspace(min(all_scores), max(all_scores), 100)
    best_threshold = None
    best_accuracy = 0
    
    for threshold in thresholds:
        predictions = [1 if score > threshold else 0 for score in all_scores]
        accuracy = sum(p == l for p, l in zip(predictions, all_labels)) / len(all_labels)
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
    
    return best_threshold, best_accuracy

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model_path = "output/glow_model_100.pth"  # Adjust path
    hparams_path = "output/hparams.json"
    
    model, hparams = load_trained_model(model_path, hparams_path, device)
    
    # Test on images
    test_folder = "test_images"  # Folder with images to test
    
    if os.path.exists(test_folder):
        results = detect_fake_images(model, hparams, test_folder, device)
        
        # Print statistics
        nll_scores = [score for _, score, _ in results]
        print(f"\nNLL Statistics:")
        print(f"Mean: {np.mean(nll_scores):.4f}")
        print(f"Std: {np.std(nll_scores):.4f}")
        print(f"Min: {np.min(nll_scores):.4f}")
        print(f"Max: {np.max(nll_scores):.4f}")
    else:
        print(f"Test folder {test_folder} not found!")