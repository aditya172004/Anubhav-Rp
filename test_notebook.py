#!/usr/bin/env python3
"""
Test script to validate the RP.ipynb notebook works correctly.
This script executes each cell and checks for errors.
"""

import sys
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("Testing RP.ipynb Notebook Cells")
print("=" * 80)

# Cell 1: Imports and installation
print("\n[Cell 1] Installing and importing packages...")
try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import warnings
    warnings.filterwarnings('ignore')
    
    # Check if packages are installed, if not install them
    try:
        from rdkit import Chem
    except ImportError:
        print("Installing rdkit...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
        from rdkit import Chem
    
    try:
        import torch
        from torch_geometric.data import Data
    except ImportError:
        print("Installing torch-geometric...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch", "torch-geometric"], check=True)
        import torch
        from torch_geometric.data import Data
    
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    from sklearn.model_selection import train_test_split
    import numpy as np
    
    print("✓ All packages imported successfully")
except Exception as e:
    print(f"✗ Error in imports: {e}")
    sys.exit(1)

# Cell 2: Load data
print("\n[Cell 2] Loading CSV data...")
try:
    local_path = 'solubility_1.csv'
    df = pd.read_csv(local_path)
    print(f'✓ Data Loaded Successfully: {len(df)} rows')
    print(df.head())
except Exception as e:
    print(f'✗ Error loading data: {e}')
    sys.exit(1)

# Cell 3: Define constants and functions
print("\n[Cell 3] Defining feature extraction functions...")
try:
    COMMON_ATOM_SYMBOLS = ['K', 'Y', 'V', 'Sm', 'Dy', 'In', 'Lu', 'Hg', 'Co', 'Mg',
                          'Cu', 'Rh', 'Hf', 'O', 'As', 'Ge', 'Au', 'Mo', 'Br', 'Ce',
                          'Zr', 'Ag', 'Ba', 'N', 'Cr', 'Sr', 'Fe', 'Gd', 'I', 'Al',
                          'B', 'Se', 'Pr', 'Te', 'Cd', 'Pd', 'Si', 'Zn', 'Pb', 'Sn',
                          'Cl', 'Mn', 'Cs', 'Na', 'S', 'Ti', 'Ni', 'Ru', 'Ca', 'Nd',
                          'W', 'H', 'Li', 'Sb', 'Bi', 'La', 'Pt', 'Nb', 'P', 'F', 'C',
                          'Re','Ta','Ir','Be','Tl']

    CHIRAL_TYPES = [Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
                    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
                    'unspecified']

    HYBRIDIZATIONS = [Chem.rdchem.HybridizationType.SP,
                      Chem.rdchem.HybridizationType.SP2,
                      Chem.rdchem.HybridizationType.SP3,
                      Chem.rdchem.HybridizationType.SP3D,
                      Chem.rdchem.HybridizationType.SP3D2,
                      'other']

    BOND_STEREO = [Chem.rdchem.BondStereo.STEREONONE,
                   Chem.rdchem.BondStereo.STEREOZ,
                   Chem.rdchem.BondStereo.STEREOE,
                   Chem.rdchem.BondStereo.STEREOANY]

    BOND_TYPES = [Chem.rdchem.BondType.SINGLE,
                  Chem.rdchem.BondType.DOUBLE,
                  Chem.rdchem.BondType.TRIPLE,
                  Chem.rdchem.BondType.AROMATIC]
    
    def one_hot_encoding(value, allowed_set):
        encoding = [0] * len(allowed_set)
        try:
            idx = allowed_set.index(value)
            encoding[idx] = 1
        except ValueError:
            encoding[-1] = 1
        return encoding

    def get_atom_features(atom):
        atom_symbol = one_hot_encoding(atom.GetSymbol(), COMMON_ATOM_SYMBOLS)
        degree = one_hot_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7])
        charge = [atom.GetFormalCharge()]
        radical_electrons = [atom.GetNumRadicalElectrons()]
        hybridization = one_hot_encoding(atom.GetHybridization(), HYBRIDIZATIONS)
        aromaticity = [1 if atom.GetIsAromatic() else 0]
        hydrogens = one_hot_encoding(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
        chirality = [1 if atom.HasProp('_ChiralityPossible') else 0]
        chirality_type = one_hot_encoding(atom.GetChiralTag(), CHIRAL_TYPES)
        features = atom_symbol + degree + charge + radical_electrons + \
                   hybridization + aromaticity + hydrogens + chirality + \
                   chirality_type
        return features

    def get_morgan_fingerprint(smiles_string, n_bits=2048, radius=2):
        mol = Chem.MolFromSmiles(smiles_string)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        fp_list = list(fp.ToBitString())
        fp_tensor = torch.tensor([int(bit) for bit in fp_list], dtype=torch.float)
        return fp_tensor

    def get_bond_features(bond):
        bond_type = one_hot_encoding(bond.GetBondType(), BOND_TYPES)
        conjugation = [1 if bond.GetIsConjugated() else 0]
        ring = [1 if bond.IsInRing() else 0]
        stereo = one_hot_encoding(bond.GetStereo(), BOND_STEREO)
        features = bond_type + conjugation + ring + stereo
        return features

    def get_descriptors(mol):
        if mol is None:
            return [0] * 7
        desc_list = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.RingCount(mol)
        ]
        return desc_list
    
    print("✓ Feature extraction functions defined")
except Exception as e:
    print(f"✗ Error defining functions: {e}")
    sys.exit(1)

# Cell 4: Define smiles_to_graph function
print("\n[Cell 4] Defining smiles_to_graph function...")
try:
    def smiles_to_graph(smiles_string, y_value):
        mol = Chem.MolFromSmiles(smiles_string)
        if mol is None:
            return None

        # Get Node Features
        node_features = []
        for atom in mol.GetAtoms():
            node_features.append(get_atom_features(atom))
        x = torch.tensor(node_features, dtype=torch.float)

        # Get Edge Features
        edge_indices = []
        edge_features = []
        for bond in mol.GetBonds():
            start_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()
            bond_feats = get_bond_features(bond)

            edge_indices.append((start_idx, end_idx))
            edge_features.append(bond_feats)
            edge_indices.append((end_idx, start_idx))
            edge_features.append(bond_feats)

        if not edge_indices:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 10), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_features, dtype=torch.float)

        # Get Target
        y = torch.tensor(y_value, dtype=torch.float)

        # Get Morgan Fingerprint
        fp = get_morgan_fingerprint(smiles_string, n_bits=2048, radius=2)
        if fp is None:
            return None
        fp = fp.unsqueeze(0)  # Make it 2D: [1, 2048] for proper batching

        # Get Descriptors
        desc_list = get_descriptors(mol)
        desc = torch.tensor(desc_list, dtype=torch.float).unsqueeze(0)  # Make it 2D: [1, 7] for proper batching

        # Create PyG Data object
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, fp=fp, desc=desc)
        data.smiles = smiles_string

        return data
    
    print("✓ smiles_to_graph function defined")
except Exception as e:
    print(f"✗ Error defining smiles_to_graph: {e}")
    sys.exit(1)

# Cell 5: Convert SMILES to graphs (test with small subset)
print("\n[Cell 5] Converting SMILES to graphs (testing with 100 samples)...")
try:
    from tqdm import tqdm
    
    df_clean = df.dropna(subset=['SMILES', 'logS'])
    print(f"Loaded {len(df_clean)} molecules.")
    
    # Test with first 100 molecules
    df_test = df_clean.head(100)
    print(f"Testing with {len(df_test)} molecules...")
    
    graph_dataset = []
    for index, row in tqdm(df_test.iterrows(), total=df_test.shape[0]):
        smiles = row['SMILES']
        log_s = row['logS']
        graph = smiles_to_graph(smiles, log_s)
        if graph:
            graph_dataset.append(graph)
    
    print(f"\n✓ Successfully converted {len(graph_dataset)} out of {len(df_test)} molecules")
except Exception as e:
    print(f"✗ Error converting SMILES: {e}")
    sys.exit(1)

# Cell 6: Create data loaders
print("\n[Cell 6] Creating data loaders...")
try:
    from sklearn.preprocessing import StandardScaler
    import joblib
    
    train_dataset, val_dataset = train_test_split(
        graph_dataset,
        test_size=0.2,
        random_state=42
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Fit descriptor scaler
    print("Fitting descriptor scaler...")
    train_descs = [data.desc.squeeze(0).numpy() for data in train_dataset]
    scaler = StandardScaler()
    scaler.fit(train_descs)
    joblib.dump(scaler, 'descriptor_scaler.pkl')
    
    # Apply scaling
    print("Applying scaling...")
    for data in train_dataset:
        scaled_desc = scaler.transform([data.desc.squeeze(0).numpy()])[0]
        data.desc = torch.tensor(scaled_desc, dtype=torch.float).unsqueeze(0)
    
    for data in val_dataset:
        scaled_desc = scaler.transform([data.desc.squeeze(0).numpy()])[0]
        data.desc = torch.tensor(scaled_desc, dtype=torch.float).unsqueeze(0)
    
    # Create DataLoaders
    BATCH_SIZE = 16  # Smaller batch for testing
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print("✓ DataLoaders created")
    
    # Check batch
    first_batch = next(iter(train_loader))
    print(f"\nBatch size (graphs): {first_batch.num_graphs}")
    print(f"Node features (x): {first_batch.x.shape}")
    print(f"FP features (fp): {first_batch.fp.shape}")
    print(f"Desc features (desc): {first_batch.desc.shape}")
    print(f"Expected FP shape: [batch_size, 2048] = [{BATCH_SIZE}, 2048]")
    print(f"Expected Desc shape: [batch_size, 7] = [{BATCH_SIZE}, 7]")
    
except Exception as e:
    print(f"✗ Error creating data loaders: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Cell 7: Define model
print("\n[Cell 7] Defining HybridGNN model...")
try:
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GATv2Conv, BatchNorm, global_mean_pool

    class HybridGNN(nn.Module):
        def __init__(self,
                     node_feat_dim=92,
                     edge_feat_dim=10,
                     fp_dim=2048,
                     desc_dim=7,
                     gnn_hidden_dim=128,
                     gnn_out_dim=256,
                     num_gnn_layers=3,
                     heads=4):
            super(HybridGNN, self).__init__()

            self.gnn_layers = nn.ModuleList()
            self.batch_norms = nn.ModuleList()

            self.gnn_layers.append(
                GATv2Conv(node_feat_dim, gnn_hidden_dim, edge_dim=edge_feat_dim, heads=heads)
            )
            self.batch_norms.append(BatchNorm(gnn_hidden_dim * heads))

            for _ in range(num_gnn_layers - 2):
                self.gnn_layers.append(
                    GATv2Conv(gnn_hidden_dim * heads, gnn_hidden_dim, edge_dim=edge_feat_dim, heads=heads)
                )
                self.batch_norms.append(BatchNorm(gnn_hidden_dim * heads))

            self.gnn_layers.append(
                GATv2Conv(gnn_hidden_dim * heads, gnn_out_dim, edge_dim=edge_feat_dim, heads=1, concat=False)
            )
            self.batch_norms.append(BatchNorm(gnn_out_dim))

            self.global_pool = global_mean_pool

            self.fused_dim = gnn_out_dim + fp_dim + desc_dim

            print(f"Model Initialized:")
            print(f"  GNN Embedding Dim: {gnn_out_dim}")
            print(f"  Fingerprint Dim:   {fp_dim}")
            print(f"  Descriptor Dim:    {desc_dim}")
            print(f"  Total Fused Dim:   {self.fused_dim}")

            self.prediction_head = nn.Sequential(
                nn.Linear(self.fused_dim, 1024),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(1024, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 1)
            )

        def forward(self, data):
            x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

            for i in range(len(self.gnn_layers)):
                x = self.gnn_layers[i](x, edge_index, edge_attr)
                x = self.batch_norms[i](x)
                x = F.elu(x)

            gnn_output = self.global_pool(x, batch)

            # FP and Desc come as [batch_size, 2048] and [batch_size, 7] from batching
            fp = data.fp
            desc = data.desc

            fused_vector = torch.cat([gnn_output, fp, desc], dim=1)

            prediction = self.prediction_head(fused_vector)

            return prediction.squeeze(1)
    
    print("✓ HybridGNN model defined")
except Exception as e:
    print(f"✗ Error defining model: {e}")
    sys.exit(1)

# Cell 8: Test model forward pass
print("\n[Cell 8] Testing model forward pass...")
try:
    model = HybridGNN(
        node_feat_dim=92,
        edge_feat_dim=10,
        fp_dim=2048,
        desc_dim=7,
        gnn_out_dim=256
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"\nModel is on device: {device}")

    example_batch = next(iter(train_loader))
    example_batch = example_batch.to(device)
    print(f"Loaded one batch onto {device}.")

    print("Testing forward pass...")
    prediction = model(example_batch)

    print(f"\n✓ Forward pass successful!")
    print(f"Batch size: {example_batch.num_graphs}")
    print(f"Prediction output shape: {prediction.shape}")
    print(f"Target 'y' shape: {example_batch.y.shape}")

    assert prediction.shape == example_batch.y.shape
    print("\n✓ Output and target shapes match. Model is ready!")

except Exception as e:
    print(f"✗ Error testing model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("✓ ALL TESTS PASSED! The notebook is working correctly.")
print("=" * 80)
