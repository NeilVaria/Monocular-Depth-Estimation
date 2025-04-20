import torch
import torch.nn as nn
import torchvision.models as models

def get_student_model(teacher_output_dim=1):
    """
    Creates a ResNet-50 student model modified for offline distillation.
    
    Args:
        teacher_output_dim (int): Output dimension (e.g. 1 for scalar depth prediction)
    
    Returns:
        nn.Module: Modified ResNet-50 model.
    """
    student = models.resnet50(pretrained=True)
    # Replace the final fully connected layer.
    student.fc = nn.Linear(student.fc.in_features, teacher_output_dim)
    return student

if __name__ == "__main__":
    # Quick test: instantiate and print the model.
    model = get_student_model(teacher_output_dim=1)
    print(model)
