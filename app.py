import streamlit as st
import torch
import torch.nn as nn
import timm
from PIL import Image
import torchvision.transforms as T

# ---- CONFIG ----
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MODEL_PATH = "../models/densenet201_warpc_e5.pth"

# These must match your dataset
# These must match your dataset
CLASS_NAMES = [
    'bottle-blue', 'bottle-blue-full', 'bottle-blue5l', 'bottle-blue5l-full',
    'bottle-dark', 'bottle-dark-full', 'bottle-green', 'bottle-green-full',
    'bottle-milk', 'bottle-milk-full', 'bottle-multicolor', 'bottle-multicolorv-full',
    'bottle-oil', 'bottle-oil-full', 'bottle-transp', 'bottle-transp-full',
    'bottle-yogurt', 'canister', 'cans', 'detergent-box', 'detergent-color',
    'detergent-transparent', 'detergent-white', 'glass-dark', 'glass-green',
    'glass-transp', 'juice-cardboard', 'milk-cardboard',
]


# ---- LOAD MODEL ONCE ----
@st.cache_resource
def load_model():
    num_classes = len(CLASS_NAMES)
    model = timm.create_model(
        "densenet201", pretrained=False, num_classes=num_classes
    )
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# ---- TRANSFORMS ----
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

def predict(img: Image.Image):
    x = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        top_prob, top_idx = probs.topk(3)
    results = []
    for p, idx in zip(top_prob, top_idx):
        results.append((CLASS_NAMES[idx.item()], float(p.item()) * 100))
    return results

# ---- STREAMLIT UI ----
st.title("WaRP-C Waste Image Classifier (DenseNet-201)")
st.write("Upload a waste image and the model will predict its class.")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    with st.spinner("Classifying..."):
        preds = predict(img)

    st.subheader("Top predictions")
    for cls, prob in preds:
        st.write(f"- **{cls}**: {prob:.1f}%")
