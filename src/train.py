import torch
from torch.utils.data import DataLoader
from convlstm_model import ConvLSTMNet
from data_loader import CloudDataset

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

dataset = CloudDataset("data/processed")
loader = DataLoader(dataset, batch_size=4, shuffle=True)

model = ConvLSTMNet().to(device)

criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 1

for epoch in range(epochs):
    total_loss = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        pred = model(x)

        loss = criterion(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")
torch.save(model.state_dict(), "../model.pth")
print("Model saved")