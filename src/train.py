import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from dataset import get_dataloaders

def train_model(data_dir, num_epochs=3, batch_size=32, learning_rate=0.001):
    # 1. Device configuration (GPU yamasa CPU dı tekseriw)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Dataset hám DataLoader-lardı shaqırıw
    train_loader, val_loader, class_names = get_dataloaders(data_dir, batch_size=batch_size)
    num_classes = len(class_names)

    # 3. Aldınnan úyretilgen ResNet18 modelin júklew
    print("Loading pre-trained ResNet18 model...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # 4. Modeldiń eń aqırǵı qabatın (layer) ózimizdiń 15 klassımızǵa sáykeslew
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)

    # 5. Loss function and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_val_acc = 0.0
    
    # Modelllerdi saqlaw ushın papka jolların tayarlaw
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_DIR = os.path.join(BASE_DIR, "models")
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_save_path = os.path.join(MODEL_DIR, "best_model.pth")
    class_file_path = os.path.join(MODEL_DIR, "classes.txt")

    print(f"Starting training for {num_epochs} epochs...\n")
    
    # 6. Training Loop
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # --- TRAINING PHASE ---
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)
        
        # --- VALIDATION PHASE ---
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
                
        val_epoch_loss = val_loss / len(val_loader.dataset)
        val_epoch_acc = val_corrects.double() / len(val_loader.dataset)
        
        time_elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}/{num_epochs} - Time: {time_elapsed:.0f}s")
        print(f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f}")
        print(f"Val Loss: {val_epoch_loss:.4f}   | Val Acc: {val_epoch_acc:.4f}")
        
        # Eger nátiyje aldınǵısınan jaqsı bolsa, modeldi saqlaw
        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"--> Saved new best model with Val Acc: {best_val_acc:.4f}")
        print("-" * 40)

    print(f"Training complete! Best Validation Accuracy: {best_val_acc:.4f}")
    
    # Klass atamaların keyin web-qollanbada paydalanıw ushın saqlap qoyıw
    with open(class_file_path, "w") as f:
        for c in class_names:
            f.write(f"{c}\n")
    print(f"Class names saved to {class_file_path}")

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    
    # Baslanıwına 3 epoxa jetkilikli. Test qılıp kóriw ushın.
    train_model(DATA_DIR, num_epochs=3, batch_size=32, learning_rate=0.001)