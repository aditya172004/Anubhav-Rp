# Molecular Property Prediction with Hybrid GNN

This repository implements a hybrid Graph Neural Network (GNN) model for predicting molecular properties (specifically solubility - logS) by fusing three types of molecular representations:

1. **Graph Neural Network embeddings** - Learned from molecular graph structure using GATv2Conv
2. **Morgan Fingerprints** - 2048-bit ECFP4 circular fingerprints
3. **Molecular Descriptors** - 7 key molecular properties (MW, LogP, TPSA, etc.)

## Features

The model extracts and fuses:
- **Atom features** (92 dimensions): atom type, degree, charge, hybridization, aromaticity, etc.
- **Bond features** (10 dimensions): bond type, conjugation, ring membership, stereochemistry
- **Morgan fingerprints** (2048 bits): circular fingerprints with radius 2
- **Molecular descriptors** (7 features): 
  - Molecular Weight
  - LogP (partition coefficient)
  - TPSA (topological polar surface area)
  - Number of H-bond donors
  - Number of H-bond acceptors
  - Number of rotatable bonds
  - Ring count

## Dataset

The model uses the `solubility_1.csv` dataset containing:
- **9,943 molecules** with SMILES representations
- **Target property**: logS (aqueous solubility)
- Additional properties: InChIKey, logP, Molecular Weight

## Installation

```bash
# Install required packages
pip install -r requirements.txt
```

## Usage

### Running the Notebook

```bash
# Option 1: Open in Jupyter Notebook
jupyter notebook RP.ipynb

# Option 2: Open in JupyterLab
jupyter lab RP.ipynb

# Option 3: Run test script to validate
python test_notebook.py
```

### Notebook Structure

The notebook contains 8 main cells:

1. **Cell 1**: Install and import dependencies (rdkit, torch-geometric, etc.)
2. **Cell 2**: Load the solubility dataset from CSV
3. **Cell 3**: Define feature extraction functions (atom/bond features, fingerprints, descriptors)
4. **Cell 4**: Define `smiles_to_graph()` function to convert SMILES to PyG Data objects
5. **Cell 5**: Convert all molecules to graph representations
6. **Cell 6**: Create train/validation splits and data loaders with scaling
7. **Cell 7**: Define the `HybridGNN` model architecture
8. **Cell 8**: Test the model forward pass

### Model Architecture

```
Input: Molecular Graph + Fingerprint + Descriptors
  │
  ├─ GNN Branch (GATv2Conv layers)
  │   ├─ 3 GATv2 layers with batch normalization
  │   └─ Global mean pooling → [256]
  │
  ├─ Morgan Fingerprint → [2048]
  │
  └─ Molecular Descriptors (scaled) → [7]
      │
      └─ Concatenate → [2311]
          │
          └─ MLP Prediction Head
              ├─ Linear(2311, 1024) + ReLU + Dropout
              ├─ Linear(1024, 512) + ReLU + Dropout
              └─ Linear(512, 1) → logS prediction
```

## Key Fixes Applied

The notebook has been fixed to address several issues:

1. **CSV Path**: Updated from Colab path (`/content/solubility_1.csv`) to local path (`solubility_1.csv`)
2. **Fingerprint Batching**: Added `.unsqueeze(0)` to convert fingerprint from 1D to 2D for proper PyG batching
3. **Descriptor Batching**: Added `.unsqueeze(0)` to convert descriptors from 1D to 2D for proper PyG batching
4. **Tensor Dimensions**: Fixed "Tensors must have same number of dimensions" error in forward pass

## Testing

Run the comprehensive test script:

```bash
python test_notebook.py
```

This will:
- Test all notebook cells sequentially
- Validate data loading and preprocessing
- Test graph conversion with 100 sample molecules
- Verify data loader batching
- Test model forward pass
- Confirm output and target shape compatibility

Expected output:
```
✓ ALL TESTS PASSED! The notebook is working correctly.
```

## Model Training (Next Steps)

To train the model, add a training loop after Cell 8:

```python
import torch.optim as optim

# Setup
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

# Training loop
for epoch in range(100):
    model.train()
    total_loss = 0
    
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        
        predictions = model(batch)
        loss = criterion(predictions, batch.y)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            predictions = model(batch)
            val_loss += criterion(predictions, batch.y).item()
    
    print(f"Epoch {epoch+1}: Train Loss = {total_loss/len(train_loader):.4f}, Val Loss = {val_loss/len(val_loader):.4f}")
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- PyTorch Geometric 2.3+
- RDKit 2023.9+
- scikit-learn 1.3+
- pandas, numpy, matplotlib, seaborn

## File Structure

```
.
├── RP.ipynb                    # Main notebook with model implementation
├── solubility_1.csv            # Dataset with 9,943 molecules
├── test_notebook.py            # Comprehensive test script
├── requirements.txt            # Python dependencies
├── descriptor_scaler.pkl       # Fitted StandardScaler (generated)
└── README.md                   # This file
```

## Notes

- The model uses deprecation warnings from RDKit regarding `GetMorganFingerprintAsBitVect`. These can be safely ignored or updated to use `MorganGenerator` in future versions.
- The descriptor scaler (`descriptor_scaler.pkl`) is fitted on training data only to prevent data leakage.
- Batch size can be adjusted based on available GPU memory (default: 64 for full dataset, 16 for testing).

## License

This project is available for educational and research purposes.
