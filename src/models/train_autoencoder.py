from pathlib import Path
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .preprocess_utils import (
    load_data, time_split,
    NUMERIC_COLS, CAT_COLS, DROP_COLS,
    load_cat_encoders, encode_cats, fit_scaler,
)

DATA_PATH = Path("data/processed/transactions_features.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True, parents=True)

class EmbeddingAutoencoder(nn.Module):
    def __init__(self, num_numeric, cat_cardinalities, emb_dims=4):
        super().__init__()
        self.emb_layers = nn.ModuleDict()
        total_emb_dim = 0
        for col, card in cat_cardinalities.items():
            dim = min(emb_dims, card)
            self.emb_layers[col] = nn.Embedding(card, dim)
            total_emb_dim += dim

        input_dim = num_numeric + total_emb_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

        self.num_numeric = num_numeric
        self.cat_cols = list(cat_cardinalities.keys())

    def forward(self, x_num, x_cat_dict):
        embs = []
        for col in self.cat_cols:
            embs.append(self.emb_layers[col](x_cat_dict[col]))
        if embs:
            x_cat = torch.cat(embs, dim=1)
            x = torch.cat([x_num, x_cat], dim=1)
        else:
            x = x_num
        z = self.encoder(x)
        out = self.decoder(z)
        return out

def main():
    df = load_data(DATA_PATH)
    df_train, _ = time_split(df)
    df_train = df_train.drop(columns=DROP_COLS)

    encoders = load_cat_encoders()
    cat_encoded = encode_cats(df_train, encoders)
    cat_cardinalities = {col: len(encoders[col]) for col in CAT_COLS}

    scaler, X_num = fit_scaler(df_train)
    joblib.dump(scaler, MODEL_DIR / "scaler_ae.pkl")

    X_cat = {col: torch.tensor(cat_encoded[col].values, dtype=torch.long) for col in CAT_COLS}
    X_num_tensor = torch.tensor(X_num, dtype=torch.float32)

    dataset = TensorDataset(X_num_tensor, *X_cat.values())
    loader = DataLoader(dataset, batch_size=2048, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmbeddingAutoencoder(num_numeric=len(NUMERIC_COLS), cat_cardinalities=cat_cardinalities)
    model.to(device)

    criterion = nn.MSELoss()
    
    optimizer = torch.optim.Adam(
    model.parameters(),
    lr=5e-4,            # smaller learning rate
    weight_decay=1e-5   # L2 regularization for stability
    )

    cat_keys = list(X_cat.keys())
    epochs = 20
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in loader:
            x_num_batch = batch[0].to(device)
            x_cat_batch = {
                col: batch[i + 1].to(device) for i, col in enumerate(cat_keys)
            }
            optimizer.zero_grad()
            recon = model(x_num_batch, x_cat_batch)
            loss = criterion(recon[:, :len(NUMERIC_COLS)], x_num_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x_num_batch.size(0)
        total_loss /= len(dataset)
        print(f"Epoch {epoch+1}/{epochs} - loss: {total_loss:.6f}")

    torch.save(model.state_dict(), MODEL_DIR / "autoencoder.pt")
    print("Autoencoder with embeddings saved.")

if __name__ == "__main__":
    main()