import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

def get_model():
    # Use pre-trained ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # Replace the final classification layer for 2 classes (Flooded vs Non-Flooded)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    
    model.eval() # Set to evaluation mode
    return model

# Image Preprocessing pipeline required for ResNet
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

def predict_disaster_image(image_path, model):
    classes = ['Flooded', 'Non-Flooded']
    
    try:
        image = Image.open(image_path).convert('RGB')
        tensor = transform(image).unsqueeze(0) # Add batch dimension
        
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted_idx = torch.max(probabilities, 0)
            
        return {
            'status': classes[predicted_idx.item()],
            'confidence': round(confidence.item() * 100, 2)
        }
    except Exception as e:
        return {'error': str(e)}

if __name__ == '__main__':
    print('Loading ResNet18 model architecture...')
    m = get_model()
    print('Deep Learning Vision Model initialized successfully!')

