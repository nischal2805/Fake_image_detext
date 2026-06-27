from pathlib import Path
import os
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, random_split

def preprocess(x):
    """Preprocessing for Glow: scale to [-0.5, 0.5]"""
    return x - 0.5

def postprocess(x):
    """Postprocessing: scale back to [0, 1]"""
    return torch.clamp(x + 0.5, 0, 1)

class ChameleonDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # Support common image formats
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
        self.images = []
        
        # Walk through all subdirectories to find images
        for root, dirs, files in os.walk(root_dir):
            for file in files:
                if file.lower().endswith(valid_extensions):
                    self.images.append(os.path.join(root, file))
        
        print(f"Found {len(self.images)} images in {root_dir}")
        
        if len(self.images) == 0:
            raise ValueError(f"No images found in {root_dir}! Check the path and image formats.")
        
    def __len__(self):
        return len(self.images)
        
    def __getitem__(self, idx):
        img_path = self.images[idx]
        try:
            # Load image and convert to RGB (handles different formats)
            image = Image.open(img_path).convert('RGB')
            
            # Apply transforms (will resize to target size)
            if self.transform:
                image = self.transform(image)
            
            # Return image with dummy label (no class conditioning)
            return image, torch.tensor([0])
            
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a black image as fallback
            if self.transform:
                # Get expected size from transform
                dummy_img = torch.zeros(3, 32, 32)  # Default size
            else:
                dummy_img = torch.zeros(3, 256, 256)
            return dummy_img, torch.tensor([0])

def get_custom_dataset(augment, dataroot, image_size=64):
    """
    Load Chameleon dataset for fake detection training
    
    Args:
        augment: Whether to apply data augmentation
        dataroot: Root directory containing the dataset
        image_size: Target image size (will resize all images to this)
    
    Returns:
        image_shape, num_classes, train_dataset, val_dataset
    """
    image_shape = (image_size, image_size, 3)
    num_classes = 1  # No class conditioning for anomaly detection
    
    # Build transform pipeline
    transforms_list = []
    
    # Data augmentation for training (helps with generalization)
    if augment:
        transforms_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),  # Good for chameleon images
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.1, 
                contrast=0.1, 
                saturation=0.1, 
                hue=0.05
            ),
            transforms.RandomResizedCrop(
                image_size, 
                scale=(0.8, 1.0), 
                ratio=(0.9, 1.1)
            ),
        ])
    else:
        # Just resize for validation
        transforms_list.append(transforms.Resize((image_size, image_size)))
    
    # Essential transforms
    transforms_list.extend([
        transforms.ToTensor(),  # Convert to tensor [0,1]
        preprocess              # Convert to [-0.5, 0.5] for Glow
    ])
    
    transform = transforms.Compose(transforms_list)
    
    # Load the Chameleon dataset
    dataset_path = os.path.join(dataroot, '0_real')
    
    if not os.path.exists(dataset_path):
        # Try alternative paths
        alt_paths = [
            dataroot,  # Maybe the images are directly in dataroot
            os.path.join(dataroot, 'chameleon'),
            os.path.join(dataroot, 'images'),
            os.path.join(dataroot, 'data')
        ]
        
        for path in alt_paths:
            if os.path.exists(path):
                dataset_path = path
                break
        else:
            raise ValueError(f"Dataset not found! Tried paths: {[dataset_path] + alt_paths}")
    
    print(f"Loading dataset from: {dataset_path}")
    
    # Create dataset
    full_dataset = ChameleonDataset(dataset_path, transform)
    
    print(f"Total images: {len(full_dataset)}")
    
    # Split dataset: 80% train, 20% validation
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    # Use fixed seed for reproducible splits
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], generator=generator
    )
    
    print(f"Dataset split: {train_size} train, {val_size} validation")
    print(f"Image shape: {image_shape}")
    
    return image_shape, num_classes, train_dataset, val_dataset

# Remove CIFAR functions - keeping only what's needed
def uniform_binning_correction(x, n_bits=8):
    """Uniform binning correction for continuous data"""
    n_bins = 2 ** n_bits
    return (x * n_bins - 0.5) / n_bins
