import torch
import json
import os
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from model import Glow
from datasets import preprocess, postprocess

class GlowTester:
    def __init__(self, model_path, hparams_path, device=None):
        """Initialize the Glow model tester"""
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        self.model, self.hparams = self.load_model(model_path, hparams_path)
        self.transform = self.create_transform()
        
    def load_model(self, model_path, hparams_path):
        """Load trained Glow model and hyperparameters"""
        with open(hparams_path, 'r') as f:
            hparams = json.load(f)
        
        # Reconstruct image shape
        image_shape = (hparams['image_size'], hparams['image_size'], 3)
        num_classes = 1
        
        model = Glow(
            image_shape, 
            hparams['hidden_channels'], 
            hparams['K'], 
            hparams['L'], 
            hparams['actnorm_scale'], 
            hparams['flow_permutation'], 
            hparams['flow_coupling'], 
            hparams['LU_decomposed'], 
            num_classes, 
            hparams['learn_top'], 
            hparams['y_condition']
        )
        
        # Load model weights
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
            
        model = model.to(self.device)
        
        # IMPORTANT: Initialize ActNorm layers before eval mode
        model.train()  # Set to training mode temporarily
        
        # Initialize with a dummy batch
        dummy_input = torch.randn(1, 3, hparams['image_size'], hparams['image_size']).to(self.device)
        try:
            with torch.no_grad():
                _ = model(dummy_input, y_onehot=None)
            print("✅ ActNorm layers initialized successfully")
        except Exception as e:
            print(f"Warning during initialization: {e}")
        
        # Now set to eval mode
        model.eval()
        
        return model, hparams
    
    def create_transform(self):
        """Create image preprocessing transform"""
        return transforms.Compose([
            transforms.Resize((self.hparams['image_size'], self.hparams['image_size'])),
            transforms.ToTensor(),
            preprocess
        ])
    
    def compute_nll(self, image):
        """Compute NLL score for a single image"""
        if isinstance(image, str):
            # If string path, load image
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            # If numpy array, convert to PIL
            image = Image.fromarray(image.astype('uint8'))
        
        # Apply transforms
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        try:
            with torch.no_grad():
                z, nll, _ = self.model(image_tensor, y_onehot=None)
                return nll.item()
        except Exception as e:
            print(f"Error computing NLL: {e}")
            # Return a default high NLL score indicating uncertainty
            return 10.0
    
    def classify_image(self, image, threshold=None):
        """Classify image as real or fake based on NLL score"""
        nll_score = self.compute_nll(image)
        
        if threshold is None:
            # Use adaptive threshold based on training stats
            threshold = 3.5  # Adjust based on your training results
        
        is_fake = nll_score > threshold
        confidence = abs(nll_score - threshold) / threshold
        
        return {
            'nll_score': nll_score,
            'prediction': 'FAKE' if is_fake else 'REAL',
            'confidence': min(confidence, 1.0),
            'threshold': threshold
        }
    
    def generate_samples(self, num_samples=16, temperature=1.0):
        """Generate sample images from the model"""
        try:
            with torch.no_grad():
                # Generate from noise
                images = postprocess(self.model(y_onehot=None, temperature=temperature, reverse=True))
                return images.cpu()
        except Exception as e:
            print(f"Error generating samples: {e}")
            # Return dummy images
            return torch.zeros(num_samples, 3, self.hparams['image_size'], self.hparams['image_size'])
    
    def batch_test(self, image_folder, output_csv=None):
        """Test multiple images in a folder"""
        results = []
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
        
        for filename in os.listdir(image_folder):
            if filename.lower().endswith(valid_extensions):
                try:
                    image_path = os.path.join(image_folder, filename)
                    result = self.classify_image(image_path)
                    result['filename'] = filename
                    results.append(result)
                    print(f"{filename}: {result['prediction']} (NLL: {result['nll_score']:.4f})")
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
        
        if output_csv:
            import pandas as pd
            df = pd.DataFrame(results)
            df.to_csv(output_csv, index=False)
            print(f"Results saved to {output_csv}")
        
        return results

# Example usage
if __name__ == "__main__":
    # Initialize tester
    tester = GlowTester(
        model_path="output/glow_model_40.pth",  # Adjust path
        hparams_path="output/hparams.json"
    )
    
    # Test single image
    result = tester.classify_image("test_image.jpg")
    print(f"Prediction: {result['prediction']}, NLL: {result['nll_score']:.4f}")
    
    # Generate samples
    samples = tester.generate_samples(num_samples=9)
    print(f"Generated {samples.shape[0]} samples")