import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
import os

def train_model(model, train_loader, val_loader, epochs=100, lr=0.01, device='cpu', results_folder="./results/"):
    """
    Training SPGNN model using NLL loss.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            
            # Forward pass
            out = model(data.x, data.edge_index, data.s_idx, data.t_idx)
            
            # Negative Log-Likelihood
            loss = F.nll_loss(out, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        
        val_loss = evaluate_model(model, val_loader, device)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")
            
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), os.path.join(results_folder, "best_spgnn_model.pth"))
            
    print(f"Training complete. Best Val Loss: {best_loss:.4f}")

def evaluate_model(model, loader, device='cpu'):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.s_idx, data.t_idx)
            loss = F.nll_loss(out, data.y)
            total_loss += loss.item()
    return total_loss / len(loader) if len(loader) > 0 else 0