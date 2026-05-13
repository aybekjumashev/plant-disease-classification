import os
import torch
import torch.nn as nn
from torchvision import models
from dataset import get_dataloaders
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Path configurations
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
    
    if not os.path.exists(MODEL_PATH):
        print("Error: Model file not found. Please train the model first.")
        return

    # Load Data (we only need the validation loader here)
    _, val_loader, class_names = get_dataloaders(DATA_DIR, batch_size=32)
    num_classes = len(class_names)

    # Load Model structure
    print("\nLoading saved model...")
    model = models.resnet18(weights=None) # We don't need to download weights again
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    # Load trained weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval() # Set model to evaluation mode

    all_preds = []
    all_labels = []

    print("Evaluating model on validation data...")
    with torch.no_grad(): # Disable gradient calculation for evaluation
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 1. Print Classification Report (Precision, Recall, F1-Score)
    print("\n" + "="*40)
    print("CLASSIFICATION REPORT")
    print("="*40)
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # 2. Plot and save Confusion Matrix
    print("\nGenerating Confusion Matrix...")
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.xticks(rotation=90)
    plt.tight_layout()
    
    # Save the plot
    cm_path = os.path.join(BASE_DIR, "models", "confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"--> Confusion matrix saved successfully to: {cm_path}")

if __name__ == "__main__":
    evaluate_model()