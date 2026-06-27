import torch
import json
import os
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from test_model import GlowTester

def analyze_model_scores():
    """Analyze what NLL scores the model produces on real chameleon images"""
    
    # Load model
    tester = GlowTester("output/glow_model_39600.pt", "output/hparams.json")
    
    # Test on your ACTUAL training images to see what NLL scores they get
    real_images_folder = "0_real"  # Your chameleon dataset
    
    print("Testing model on REAL chameleon images from training set...")
    
    real_scores = []
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
    
    # Test first 50 images from your real dataset
    count = 0
    for filename in os.listdir(real_images_folder):
        if filename.lower().endswith(valid_extensions) and count < 50:
            try:
                image_path = os.path.join(real_images_folder, filename)
                nll_score = tester.compute_nll(image_path)
                real_scores.append(nll_score)
                print(f"{filename}: {nll_score:.4f}")
                count += 1
            except Exception as e:
                print(f"Error with {filename}: {e}")
    
    if real_scores:
        print(f"\n📊 REAL Chameleon Images Statistics:")
        print(f"   Mean NLL: {np.mean(real_scores):.4f}")
        print(f"   Std NLL:  {np.std(real_scores):.4f}")
        print(f"   Min NLL:  {np.min(real_scores):.4f}")
        print(f"   Max NLL:  {np.max(real_scores):.4f}")
        print(f"   95th percentile: {np.percentile(real_scores, 95):.4f}")
        
        # Suggest optimal threshold
        suggested_threshold = np.mean(real_scores) + 2 * np.std(real_scores)
        print(f"\n💡 SUGGESTED THRESHOLD: {suggested_threshold:.4f}")
        print(f"   (This should classify 95% of your real images as REAL)")
        
        # Plot distribution
        plt.figure(figsize=(10, 6))
        plt.hist(real_scores, bins=20, alpha=0.7, color='green', label='Real Chameleon Images')
        plt.axvline(np.mean(real_scores), color='blue', linestyle='--', label=f'Mean: {np.mean(real_scores):.3f}')
        plt.axvline(suggested_threshold, color='red', linestyle='--', label=f'Suggested Threshold: {suggested_threshold:.3f}')
        plt.xlabel('NLL Score')
        plt.ylabel('Frequency')
        plt.title('NLL Score Distribution for Real Chameleon Images')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('nll_distribution.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        return suggested_threshold
    else:
        print("❌ No images could be processed!")
        return None

if __name__ == "__main__":
    suggested_threshold = analyze_model_scores()
    
    if suggested_threshold:
        print(f"\n🔧 TO FIX YOUR STREAMLIT APP:")
        print(f"   Change the default threshold from 3.5 to {suggested_threshold:.2f}")
        print(f"   Or use the slider to adjust it in the app")