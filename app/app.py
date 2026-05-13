import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import streamlit as st
import torch.nn.functional as F

# Path Configurations
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
CLASSES_PATH = os.path.join(BASE_DIR, "models", "classes.txt")

# Set Streamlit Page Config
st.set_page_config(page_title="Plant Disease Classifier", page_icon="🌿", layout="centered")

@st.cache_resource
def load_model_and_classes():
    """Loads the trained PyTorch model and class names."""
    # Load class names
    if not os.path.exists(CLASSES_PATH):
        st.error("Classes file not found. Please train the model first.")
        return None, []
    
    with open(CLASSES_PATH, "r") as f:
        class_names = [line.strip() for line in f.readlines()]
    
    # Load model
    if not os.path.exists(MODEL_PATH):
        st.error("Model file not found. Please train the model first.")
        return None, []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(class_names)
    
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval() # Set model to evaluation mode
    
    return model, class_names, device

def transform_image(image):
    """Applies the same transformations used during validation."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0) # Add batch dimension

# Main UI
st.title("🌿 Plant Disease Image Classification")
st.write("Upload an image of a plant leaf, and the model will predict its disease or whether it is healthy.")

model, class_names, device = load_model_and_classes()

if model is not None:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Image', use_column_width=True)
        
        st.write("Classifying...")
        
        # Preprocess the image
        input_tensor = transform_image(image).to(device)
        
        # Make prediction
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = F.softmax(output, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
            
        predicted_class = class_names[predicted_idx.item()]
        confidence_score = confidence.item() * 100
        
        st.success(f"**Prediction:** {predicted_class}")
        st.info(f"**Confidence:** {confidence_score:.2f}%")
        
        # Show top 3 predictions
        st.write("### Top 3 Predictions")
        top3_prob, top3_idx = torch.topk(probabilities, 3)
        for i in range(3):
            c_name = class_names[top3_idx[0][i].item()]
            c_prob = top3_prob[0][i].item() * 100
            st.write(f"- {c_name}: {c_prob:.2f}%")