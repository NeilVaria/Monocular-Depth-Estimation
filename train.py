import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets.kitti import KittiEigenDataset
# Import your student model – ensure you have defined a student model in models/student.py
from models.student import StudentModel  

def train_student(data_path, pseudo_depth_dir, batch_size=8, num_epochs=20, learning_rate=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize dataset that loads images and pseudo depth maps
    train_dataset = KittiEigenDataset(
        data_path=data_path,
        split='train',
        pseudo_depth_dir=pseudo_depth_dir  # Teacher predictions as targets
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    
    # Initialize your student model (e.g., a ResNet50+decoder model for depth estimation)
    student = StudentModel()
    student = student.to(device)
    
    # Define loss function (L1 loss works well for depth regression)
    criterion = nn.L1Loss()
    
    # Define an optimizer (Adam is a common choice)
    optimizer = optim.Adam(student.parameters(), lr=learning_rate)
    
    print("Starting training...")
    for epoch in range(num_epochs):
        student.train()
        running_loss = 0.0
        
        for batch in train_loader:
            # Get image and teacher depth target
            images = batch['image'].to(device)         # Shape: [B, 3, H, W]
            teacher_depth = batch['depth'].to(device)    # Shape: [B, 1, H, W]
            
            # Forward pass: compute student depth
            student_depth = student(images)  # Ensure output shape matches teacher_depth
            
            # Compute the distillation loss between student and teacher outputs
            loss = criterion(student_depth, teacher_depth)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
        
        epoch_loss = running_loss / len(train_dataset)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")
    
    # Save the student model's weights after training
    torch.save(student.state_dict(), os.path.join(data_path, "student_model.pth"))
    print("Training complete. Model saved.")

if __name__ == "__main__":
    # Paths (update these based on your directory structure)
    data_path = "d:/Projects/final_year_project/data/eigen_train_files"
    pseudo_depth_dir = os.path.join(data_path, "teacher_depth")
    
    train_student(data_path, pseudo_depth_dir)
