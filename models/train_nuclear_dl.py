import os
import json
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure directories exist
os.makedirs('models/saved', exist_ok=True)
os.makedirs('reports/eda', exist_ok=True)

# 1. Load Data
print('--- Loading 40,000-Row Dataset ---')
df = pd.read_csv('data/raw/nuclear_sensors_40k.csv')

X = df.drop(columns=['target_status']).values
y = df['target_status'].values

# 2. Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler for online inference in Streamlit
joblib.dump(scaler, 'models/saved/scaler.pkl')
print('Scaler saved to models/saved/scaler.pkl')

# Convert to PyTorch Tensors
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

# 4. Define Deep Learning Architecture (PyTorch MLP)
class NuclearPredictorNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(NuclearPredictorNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),
            
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x):
        return self.net(x)

input_dim = X_train.shape[1]
model = NuclearPredictorNN(input_dim=input_dim, num_classes=3)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.005)

# 5. Model Training Loop
epochs = 25
loss_history = []
print(f'\n--- Training PyTorch Deep Learning Model ({epochs} Epochs) ---')

for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * batch_X.size(0)
        
    epoch_loss = running_loss / len(train_dataset)
    loss_history.append(epoch_loss)
    if epoch % 5 == 0 or epoch == 1:
        print(f'Epoch {epoch:02d}/{epochs} | Loss: {epoch_loss:.4f}')

# Save Trained Model Weights
torch.save(model.state_dict(), 'models/saved/nuclear_dl_model.pth')
print('Trained model weights saved to models/saved/nuclear_dl_model.pth')

# 6. Model Evaluation
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_tensor)
    _, predictions = torch.max(test_outputs, 1)

preds_np = predictions.numpy()
report_dict = classification_report(y_test, preds_np, output_dict=True, target_names=['Normal', 'Warning', 'Critical'])

print('\n--- Classification Report ---')
print(classification_report(y_test, preds_np, target_names=['Normal', 'Warning', 'Critical']))

# Save Evaluation Score Report
with open('reports/eda/model_evaluation_metrics.json', 'w') as f:
    json.dump(report_dict, f, indent=4)

# 7. Generate Evaluation Plots
# Loss Curve
plt.figure(figsize=(7, 4))
plt.plot(range(1, epochs + 1), loss_history, marker='o', color='#3498db', linewidth=2)
plt.title('PyTorch Model Training Loss Curve', fontsize=12, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Cross Entropy Loss')
plt.grid(True)
plt.tight_layout()
plt.savefig('reports/eda/04_training_loss_curve.png', dpi=300)
plt.close()

# Confusion Matrix
cm = confusion_matrix(y_test, preds_np)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Warning', 'Critical'], yticklabels=['Normal', 'Warning', 'Critical'])
plt.title('Test Set Confusion Matrix', fontsize=12, fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig('reports/eda/05_confusion_matrix.png', dpi=300)
plt.close()

print('Saved evaluation charts: 04_training_loss_curve.png & 05_confusion_matrix.png')
