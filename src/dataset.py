import torch
import torch.nn.functional as F
from torch_geometric.data import InMemoryDataset, Data
from rdkit import Chem
from tqdm.notebook import tqdm 
import numpy as np

class MyQM9(InMemoryDataset):
    def __init__(self, root, dataframe=None, transform=None, pre_transform=None):
        self.df = dataframe
        super().__init__(root, transform, pre_transform)
        # Only load if processed file exists, otherwise process() is called automatically
        print(self.processed_paths)
        self.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return ['qm9_v1.pt']

    def process(self):
        print("Processing Dataset...")
        data_list = []
        
        # Mappings
        atom_map = {'H': 0, 'C': 1, 'N': 2, 'O': 3, 'F': 4}
        NUM_ATOM_CLASSES = 6 
        
        hyb_map = {
            Chem.rdchem.HybridizationType.SP: 0,
            Chem.rdchem.HybridizationType.SP2: 1,
            Chem.rdchem.HybridizationType.SP3: 2,
            Chem.rdchem.HybridizationType.S: 3, 
        }
        NUM_HYB_CLASSES = 5 
        
        bond_map = {
            Chem.rdchem.BondType.SINGLE: 0,
            Chem.rdchem.BondType.DOUBLE: 1,
            Chem.rdchem.BondType.TRIPLE: 2,
            Chem.rdchem.BondType.AROMATIC: 3
        }
        NUM_BOND_CLASSES = 4

        for row in tqdm(self.df.itertuples(), total=self.df.shape[0]):
            
            # 1. Get SMILES 
            smile = row.smiles 
            
            # 2. Get Target
            target_values = [row.gap, row.mu, row.u0]
            
            mol = Chem.MolFromSmiles(smile)
            if mol is None: continue

            # --- NODES ---
            x_indices = []
            for atom in mol.GetAtoms():
                # Use .get(symbol, 5) to handle unexpected atoms safely
                a_idx = atom_map.get(atom.GetSymbol(), 5)
                arom_val = 1 if atom.GetIsAromatic() else 0 
                hyb_idx = hyb_map.get(atom.GetHybridization(), 4)
                
                x_indices.append([a_idx, arom_val, hyb_idx])
            
            x_tensor = torch.tensor(x_indices, dtype=torch.long)
            
            # One-Hot Encoding
            oh_atom = F.one_hot(x_tensor[:, 0], num_classes=NUM_ATOM_CLASSES)
            scalar_arom = x_tensor[:, 1].unsqueeze(1)
            oh_hyb = F.one_hot(x_tensor[:, 2], num_classes=NUM_HYB_CLASSES)
            
            x_float = torch.cat([oh_atom, scalar_arom, oh_hyb], dim=1).float()

            # --- EDGES ---
            src, dst, edge_types = [], [], []
            for bond in mol.GetBonds():
                u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                btype = bond_map.get(bond.GetBondType(), 0)
                src.extend([u, v])
                dst.extend([v, u])
                edge_types.extend([btype, btype])
            
            edge_index = torch.tensor([src, dst], dtype=torch.long)
            edge_types_tensor = torch.tensor(edge_types, dtype=torch.long)
            
            if len(edge_types) > 0:
                edge_attr_float = F.one_hot(edge_types_tensor, num_classes=NUM_BOND_CLASSES).float()
            else:
                edge_attr_float = torch.empty((0, NUM_BOND_CLASSES), dtype=torch.float)

            # --- TARGET ---
            y = torch.tensor([target_values], dtype=torch.float)

            data = Data(x=x_float, edge_index=edge_index, edge_attr=edge_attr_float, y=y)
            data_list.append(data)

        self.save(data_list, self.processed_paths[0])
