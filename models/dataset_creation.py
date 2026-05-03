import torch
import numpy as np
from torch_geometric.data import Data
import random
def create_training_instance(G, source, target, skyline_paths):
    """
    Algorithm 6.1: Categorizes nodes into Types 0, 1, and 2.
    Y[i] = 1 if node is on a skyline path.
    Y[i] = 2 if node is a 1-hop neighbor of a type-1 node.
    Y[i] = 0 otherwise.
    """
    node_to_idx = {node: i for i, node in enumerate(G.nodes())}
    num_nodes = G.number_of_nodes()
    labels = np.zeros(num_nodes, dtype=int)
    
    # Type 1: Nodes on skyline paths
    type1_nodes = set()
    for path, _ in skyline_paths:
        type1_nodes.update(path)
    
    for node in type1_nodes:
        if node in node_to_idx:
            labels[node_to_idx[node]] = 1
        
    # Type 2: 1-hop neighbors of Type 1
    for node in type1_nodes:
        if node not in G: continue
        for neighbor in G.neighbors(node):
            if neighbor in node_to_idx:
                idx = node_to_idx[neighbor]
                if labels[idx] == 0:
                    labels[idx] = 2
                
    # Normalized Coordinates: Using 'lat' and 'lon' from Oldenburg loader
    coords = []
    for n in G.nodes():
        node_data = G.nodes[n]
        coords.append([node_data.get('lat', 0), node_data.get('lon', 0)])
    
    coords = np.array(coords)
    coords_min = coords.min(axis=0)
    coords_max = coords.max(axis=0)
    normalized_coords = (coords - coords_min) / (coords_max - coords_min + 1e-9)
    
    # Edge Index for PyTorch Geometric
    edges = list(G.edges())
    edge_index = []
    for u, v in edges:
        edge_index.append([node_to_idx[u], node_to_idx[v]])
        edge_index.append([node_to_idx[v], node_to_idx[u]]) 
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    return Data(
        x=torch.tensor(normalized_coords, dtype=torch.float),
        y=torch.tensor(labels, dtype=torch.long),
        edge_index=edge_index,
        s_idx=torch.tensor([node_to_idx[source]], dtype=torch.long),
        t_idx=torch.tensor([node_to_idx[target]], dtype=torch.long)
    )

def augment_data(G, query_results):
    """
    Section 6.5.1: Data Augmentation Strategies.
    query_results: list of (source, target, skyline_paths)
    
    This function generates synthetic training instances from a small set of
    ground-truth or approximate skyline paths.
    """
    augmented = []
    for s, t, paths in query_results:
        for p, _ in paths:
            if len(p) < 2: continue
            
            # Any sub-segment of a skyline path is also a skyline path
            if len(p) >= 4:
                for i in range(len(p)-1):
                    for j in range(i+2, len(p)+1):
                        sub_p = p[i:j]
                        if len(sub_p) == len(p): continue 
                        augmented.append((sub_p[0], sub_p[-1], [(sub_p, None)]))
            
            # Neighbors of endpoints
            s_neighbors = [n for n in G.neighbors(s) if n not in p]
            t_neighbors = [n for n in G.neighbors(t) if n not in p]
            random.shuffle(s_neighbors)
            random.shuffle(t_neighbors)
            for sn in s_neighbors[:3]: 
                new_p = [sn] + p
                augmented.append((sn, t, [(new_p, None)]))
                
            for tn in t_neighbors[:3]:
                new_p = p + [tn]
                augmented.append((s, tn, [(new_p, None)]))
                
            for sn in s_neighbors[:2]:
                for tn in t_neighbors[:2]:
                    new_p = [sn] + p + [tn]
                    augmented.append((sn, tn, [(new_p, None)]))
                    
    return augmented

# NOTE on TSP-GNN:
# For TSP-GNN, simply use create_training_instance(GL, s, t, paths_on_GL)
# where GL is the abstracted graph and paths_on_GL are paths found using Algorithm 3.