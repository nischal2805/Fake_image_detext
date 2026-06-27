import streamlit as st
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import traceback
import os
import glob

from model import Glow
from datasets import preprocess

st.set_page_config(
    page_title="🦎 Glow Fake Image Detector",
    page_icon="🦎",
    layout="wide"
)

def get_real_images(image_dir, num_images=4, image_size=64):
    """Load a few real images from your dataset for ActNorm initialization."""
    # Use raw string and backslashes for Windows paths
    image_dir = r"D:\0_real\0_real"
    image_paths = glob.glob(os.path.join(image_dir, "*.jpg")) + \
                  glob.glob(os.path.join(image_dir, "*.png"))
    images = []
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        preprocess
    ])
    for path in image_paths[:num_images]:
        img = Image.open(path).convert('RGB')
        img_tensor = transform(img)
        images.append(img_tensor)
    if images:
        return torch.stack(images)
    else:
        return None

class SingleGlowTester:
    def __init__(self, model_path, image_dir, device=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
        self.model = None
        self.config = None
        self.transform = None
        self.actnorm_initialized = False
        self.load_model(model_path, image_dir)

    def load_model(self, model_path, image_dir):
        try:
            st.info(f"Loading model from: {model_path}")
            model_data = torch.load(model_path, map_location=self.device)
            self.config = model_data['config']
            image_shape = (self.config['image_size'], self.config['image_size'], 3)
            self.model = Glow(
                image_shape,
                self.config['hidden_channels'],
                self.config['K'],
                self.config['L'],
                self.config.get('actnorm_scale', 1.0),
                self.config.get('flow_permutation', 'invconv'),
                self.config.get('flow_coupling', 'additive'),
                self.config.get('LU_decomposed', False),
                1,
                self.config.get('learn_top', False),
                False
            )
            # Load weights (inference_model.pth always uses 'model_state_dict')
            state_dict = model_data['model_state_dict']
            self.model.load_state_dict(state_dict, strict=False)
            self.model = self.model.to(self.device)
            # ActNorm initialization: run real images in train mode
            real_batch = get_real_images(image_dir, num_images=4, image_size=self.config['image_size'])
            if real_batch is not None:
                real_batch = real_batch.to(self.device)
                with torch.no_grad():
                    self.model.train()
                    _ = self.model(real_batch, y_onehot=None)
                    self.model.eval()
                self.actnorm_initialized = True
                st.success("ActNorm initialized with real images!")
            else:
                st.warning("No real images found for ActNorm initialization!")
            self.transform = transforms.Compose([
                transforms.Resize((self.config['image_size'], self.config['image_size'])),
                transforms.ToTensor(),
                preprocess
            ])
        except Exception as e:
            st.error(f"Error loading model: {e}")
            st.code(traceback.format_exc())

    def compute_nll(self, image):
        try:
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                z, nll, _ = self.model(image_tensor, y_onehot=None)
                score = nll.item()
            return score
        except Exception as e:
            st.error(f"Error computing NLL: {e}")
            return 999.0

    def classify_image(self, image, threshold=5.0):
        nll_score = self.compute_nll(image)
        is_fake = nll_score > threshold
        return {
            'nll': nll_score,
            'prediction': 'FAKE' if is_fake else 'REAL',
            'threshold': threshold,
            'is_valid': nll_score < 999.0
        }

@st.cache_resource
def load_best_model():
    model_path = "output_production/fold_1/inference_model.pth"
    image_dir = r"D:\0_real\0_real"  # <-- Use raw string for Windows path
    if not os.path.exists(model_path):
        st.error(f"Model not found: {model_path}")
        return None
    return SingleGlowTester(model_path, image_dir)

def main():
    st.title("🦎 Glow Fake Image Detector (Fold 0 Only)")
    st.markdown("ActNorm layers are initialized with real images from your dataset before inference.")
    tester = load_best_model()
    if tester is None:
        st.stop()
    st.success("Model loaded. Ready for inference!")
    threshold = st.slider("Detection Threshold", 2.0, 10.0, 5.0, 0.1)
    uploaded_file = st.file_uploader("Choose an image...", type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
        with col2:
            with st.spinner("Analyzing image..."):
                result = tester.classify_image(image, threshold=threshold)
            if result['is_valid']:
                st.markdown(f"**Prediction:** {'🟢 REAL' if result['prediction']=='REAL' else '🔴 FAKE'}")
                st.markdown(f"**NLL Score:** {result['nll']:.3f}")
            else:
                st.error("Error: Model returned invalid NLL (ActNorm may not be initialized)")

if __name__ == "__main__":
    main()
