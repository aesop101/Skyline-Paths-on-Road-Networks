import torch
import numpy as np
import networkx as nx
from torch_geometric.data import Data

def nx_to_pyg(G, num_costs=1):
    """
    Convert a NetworkX graph to a PyG Data object.
    Nodes must have 'lat', 'lon' (and optionally 'lat_norm', 'lon_norm').
    Edges must have 'costs' (numpy array).
    """
    # Node features: prefer normalised coords if present
    node_features = []
    for node in sorted(G.nodes()):
        attrs = G.nodes[node]
        lat = attrs.get("lat_norm", attrs.get("lat", 0.0))
        lon = attrs.get("lon_norm", attrs.get("lon", 0.0))
        node_features.append([lat, lon])

    x = torch.tensor(node_features, dtype=torch.float)

    # Build a stable node → index mapping (nodes may not be 0-indexed)
    node_list = sorted(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(node_list)}

    # Edge index
    edge_pairs = []
    edge_attr = []
    for u, v, data in G.edges(data=True):
        ui, vi = node_to_idx[u], node_to_idx[v]
        edge_pairs.append([ui, vi])
        edge_pairs.append([vi, ui])  # undirected → both directions
        cost = data["costs"]
        edge_attr.append(cost)
        edge_attr.append(cost)

    edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(np.array(edge_attr), dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.node_to_idx = node_to_idx  # attach for downstream use
    return data

def pyg_to_nx(data):
    """
    Convert a PyG Data object back to NetworkX (basic structure).
    """
    G = nx.Graph()
    edge_index = data.edge_index.t().tolist()
    for u, v in edge_index:
        G.add_edge(u, v)
    
    for i, features in enumerate(data.x.tolist()):
        G.nodes[i]['lat'] = features[0]
        G.nodes[i]['lon'] = features[1]
        
    return G
