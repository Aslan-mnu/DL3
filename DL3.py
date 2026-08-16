import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.preprocessing import StandardScaler

# 1. Dataseti oxuyuruq (Excel fayli)
here = os.path.dirname(os.path.abspath(__file__))
df = pd.read_excel(os.path.join(here, "fraud_dataset.xlsx"))

X = df.drop("target", axis=1).values
y = df["target"].values

# 3. StandartScaler
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 4. Torch tensor
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32).view(-1, 1)


# 5. Model
class FraudNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(5, 16)   
        self.fc2 = nn.Linear(16, 8)   
        self.fc3 = nn.Linear(8, 1)    

    def forward(self, x):
        x = torch.relu(self.fc1(x))   
        x = torch.relu(self.fc2(x))   
        x = torch.sigmoid(self.fc3(x))
        return x


model = FraudNet()
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 6. Training
epochs = 4000
for epoch in range(epochs):
    y_pred = model(X)
    loss = criterion(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 400 == 0:
        print(f"Epoch {epoch + 1}  Loss {loss.item():.4f}")


# 7. Accuracy 
with torch.no_grad():
    probs = model(X)
    preds = (probs >= 0.5).float()

    correct = (preds == y).float().mean().item()
    accuracy = correct * 100
    print(f"\nTrain Accuracy: {accuracy:.2f}%")


# 8. Risk faizi
new_transaction = torch.tensor([[2500, 3, 45, 1, 4]], dtype=torch.float32)
new_transaction = torch.tensor(scaler.transform(new_transaction.numpy()), dtype=torch.float32)

with torch.no_grad():
    prob = model(new_transaction).item()
    print(f"Risk faizi: {prob * 100:.2f}%")