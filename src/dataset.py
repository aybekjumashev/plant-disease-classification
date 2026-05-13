import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np

def get_dataloaders(data_dir, batch_size=32, train_split=0.8):
    """
    Loads the dataset from the given directory, applies data augmentation to the 
    training set, and returns PyTorch DataLoaders for training and validation.
    """
    
    # 1. Define transformations (Data Augmentation for training)
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 2. Define transformations for validation (No augmentation)
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. Load dataset twice to apply different transformations
    dataset_train = datasets.ImageFolder(root=data_dir, transform=train_transforms)
    dataset_val = datasets.ImageFolder(root=data_dir, transform=val_transforms)

    # 4. Create indices to split data into Train and Validation sets
    num_samples = len(dataset_train)
    indices = list(range(num_samples))
    np.random.shuffle(indices)
    
    split = int(np.floor(train_split * num_samples))
    train_idx, val_idx = indices[:split], indices[split:]

    # 5. Create subsets
    train_subset = Subset(dataset_train, train_idx)
    val_subset = Subset(dataset_val, val_idx)

    # 6. Create DataLoaders
    # Note: num_workers=0 is safer on Windows to avoid Multiprocessing errors
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)

    class_names = dataset_train.classes
    
    print(f"Total images: {num_samples}")
    print(f"Training images: {len(train_subset)}")
    print(f"Validation images: {len(val_subset)}")
    print(f"Total classes: {len(class_names)}")
    print(f"Classes: {class_names}")

    return train_loader, val_loader, class_names

if __name__ == "__main__":
    # Get absolute path to the data folder automatically
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIRECTORY = os.path.join(BASE_DIR, "data")
    
    try:
        train_dl, val_dl, classes = get_dataloaders(DATA_DIRECTORY, batch_size=16)
        print("\nDataLoaders created successfully!")
    except Exception as e:
        print(f"\nError loading data: {e}")