from fastapi import FastAPI, File, UploadFile
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io

app = FastAPI(title="Nordvik QA API")

# Chargement du modèle (sur CPU pour que ça tourne partout en local)
device = torch.device("cpu")
model = models.resnet18(weights=None)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)
model.load_state_dict(torch.load('defect_model.pth', map_location=device))
model.eval()

# Les noms des classes générées (ordre alphabétique par défaut avec ImageFolder)
class_names = ['defective', 'good']

data_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    tensor = data_transforms(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(tensor)
        _, preds = torch.max(outputs, 1)
        confidence = torch.nn.functional.softmax(outputs, dim=1)[0][preds[0]].item()
        
    return {
        "filename": file.filename,
        "prediction": class_names[preds[0].item()],
        "confidence": round(confidence * 100, 2)
    }