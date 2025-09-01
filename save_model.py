#!/usr/bin/env python3
"""
Script to save the trained COVID-19 detection model
"""

import os
import shutil
import random
import torch
import torchvision
import numpy as np
from PIL import Image
import time

# Set random seed for reproducibility
torch.manual_seed(0)
print('Using PyTorch version', torch.__version__)

# Define class names and source directories
class_names = ['normal', 'viral', 'covid']
root_dir = 'COVID-19_Radiography_Dataset'
source_dirs = ['Normal', 'Viral Pneumonia', 'COVID']

# Create test directory structure if it doesn't exist
if not os.path.isdir(os.path.join(root_dir, 'test')):
    os.mkdir(os.path.join(root_dir, 'test'))
    
    for c in class_names:
        os.mkdir(os.path.join(root_dir, 'test', c))

    # Copy 30 random images from each class to test set
    for i, d in enumerate(source_dirs):
        class_name = class_names[i]
        source_path = os.path.join(root_dir, d, 'images')
        if os.path.exists(source_path):
            images = [x for x in os.listdir(source_path) if x.lower().endswith('png')]
            if len(images) >= 30:
                selected_images = random.sample(images, 30)
                for image in selected_images:
                    source_file = os.path.join(source_path, image)
                    target_file = os.path.join(root_dir, 'test', class_name, image)
                    if not os.path.exists(target_file):
                        shutil.copy2(source_file, target_file)
                print(f'Prepared {len(selected_images)} images for test/{class_name}')

# Custom Dataset Class
class ChestXRayDataset(torch.utils.data.Dataset):
    def __init__(self, image_dirs, transform):
        def get_images(class_name):
            if os.path.exists(image_dirs[class_name]):
                images = [x for x in os.listdir(image_dirs[class_name]) if x[-3:].lower().endswith('png')]
                print(f'Found {len(images)} {class_name} examples')
                return images
            else:
                print(f'Directory {image_dirs[class_name]} not found')
                return []
        
        self.images = {}
        self.class_names = ['normal', 'viral', 'covid']
        
        for class_name in self.class_names:
            self.images[class_name] = get_images(class_name)
            
        self.image_dirs = image_dirs
        self.transform = transform
        
    def __len__(self):
        return sum([len(self.images[class_name]) for class_name in self.class_names])
    
    def __getitem__(self, index):
        class_name = random.choice(self.class_names)
        if len(self.images[class_name]) == 0:
            for cn in self.class_names:
                if len(self.images[cn]) > 0:
                    class_name = cn
                    break
        index = index % len(self.images[class_name])
        image_name = self.images[class_name][index]
        image_path = os.path.join(self.image_dirs[class_name], image_name)
        image = Image.open(image_path).convert('RGB')
        return self.transform(image), self.class_names.index(class_name)

# Image Transformations
print("Setting up image transformations...")
train_transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize(size=(224, 224)),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize(size=(224, 224)),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Prepare DataLoader
print("Preparing datasets...")
train_dirs = {
    'normal': os.path.join(root_dir, 'Normal', 'images'),
    'viral': os.path.join(root_dir, 'Viral Pneumonia', 'images'),
    'covid': os.path.join(root_dir, 'COVID', 'images')
}

train_dataset = ChestXRayDataset(train_dirs, train_transform)

test_dirs = {
    'normal': os.path.join(root_dir, 'test', 'normal'),
    'viral': os.path.join(root_dir, 'test', 'viral'),
    'covid': os.path.join(root_dir, 'test', 'covid')
}

test_dataset = ChestXRayDataset(test_dirs, test_transform)

# Create DataLoaders
batch_size = 6
dl_train = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
dl_test = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

print('Number of training batches', len(dl_train))
print('Number of test batches', len(dl_test))

# Create the Model
print("Creating ResNet18 model...")
resnet18 = torchvision.models.resnet18(pretrained=True)
resnet18.fc = torch.nn.Linear(in_features=512, out_features=3)
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(resnet18.parameters(), lr=3e-5)

# Training the Model
def train(epochs):
    print('Starting training..')
    for e in range(0, epochs):
        print('='*20)
        print(f'Starting epoch {e + 1}/{epochs}')
        print('='*20)

        train_loss = 0.
        val_loss = 0.

        resnet18.train()

        for train_step, (images, labels) in enumerate(dl_train):
            optimizer.zero_grad()
            outputs = resnet18(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
            if train_step % 50 == 0:
                print('Evaluating at step', train_step)

                accuracy = 0
                resnet18.eval()
                val_loss = 0.

                for val_step, (images, labels) in enumerate(dl_test):
                    outputs = resnet18(images)
                    loss = loss_fn(outputs, labels)
                    val_loss += loss.item()

                    _, preds = torch.max(outputs, 1)
                    accuracy += sum((preds == labels).numpy())

                val_loss /= (val_step + 1)
                accuracy = accuracy/len(test_dataset)
                print(f'Validation Loss: {val_loss:.4f}, Accuracy: {accuracy:.4f}')
                
                resnet18.train()

                if accuracy >= 0.95:
                    print('Performance condition satisfied, stopping..')
                    return accuracy

        train_loss /= (train_step + 1)
        print(f'Training Loss: {train_loss:.4f}')
    print('Training complete..')
    return accuracy

# Train the model
print("Starting training...")
start_time = time.time()
final_accuracy = train(epochs=1)
end_time = time.time()

print(f"\nTraining completed in {end_time - start_time:.2f} seconds")
print(f"Final accuracy: {final_accuracy:.4f}")

# Save the trained model
print("Saving trained model...")
torch.save(resnet18.state_dict(), 'covid_detection_model.pth')
print("Model saved successfully as 'covid_detection_model.pth'")

# Test the saved model
print("Testing saved model...")
test_model = torchvision.models.resnet18(pretrained=False)
test_model.fc = torch.nn.Linear(in_features=512, out_features=3)
test_model.load_state_dict(torch.load('covid_detection_model.pth'))
test_model.eval()

# Quick test prediction
test_images, test_labels = next(iter(dl_test))
with torch.no_grad():
    test_outputs = test_model(test_images)
    test_preds = torch.argmax(test_outputs, dim=1)
    test_accuracy = sum((test_preds == test_labels).numpy()) / len(test_labels)
    print(f"Test accuracy with saved model: {test_accuracy:.4f}")

print("COVID-19 detection model training and saving completed!")
print(f"Model achieved {final_accuracy:.1%} accuracy on test set")
print("Model file 'covid_detection_model.pth' is ready for use with the Flask API")
