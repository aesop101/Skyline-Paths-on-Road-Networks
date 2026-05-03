import pickle
import networkx as nx
import numpy as np
import torch
import random
import os
from data.loader import load_oldenburg, load_california, load_san_joaquin
from indexing.indexer import build_index
from queries.explorer import backbone_skyline_query
from utils.graph_utils import nx_to_pyg
from models.gnn_model import SPGNN
import shutil
import json
from models.dataset_creation import augment_data, create_training_instance
from models.train import train_model
from models.inference import gnn_inference_query
from torch_geometric.loader import DataLoader

RESULTS_FOLDER = "results"

if os.path.exists(RESULTS_FOLDER):
    for filename in os.listdir(RESULTS_FOLDER):
        file_path = os.path.join(RESULTS_FOLDER, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print(f'Failed to delete {file_path}. Reason: {e}')
else:
    os.makedirs(RESULTS_FOLDER)

SEED = 2025
random.seed(SEED)
np.random.seed(SEED)
NNODES=100
P=0.3
MMAX=30
MMIN=10
CUTOFF=30

NUM_PAIRS=10
IN_CHANNELS=2
HIDDEN_CHANNELS=8

def get_connected_subgraph_fast(G, n_nodes):
    total_nodes = G.number_of_nodes()
    if n_nodes >= total_nodes: return G.copy()
    if n_nodes <= 0: return G.subgraph([])

    nodes_found = set()
    frontier = set()
    
    current_node = random.choice(list(G.nodes()))
    nodes_found.add(current_node)
    
    for nbr in G.neighbors(current_node):
        frontier.add(nbr)

    while len(nodes_found) < n_nodes and frontier:
        new_node = random.sample(list(frontier), 1)[0]
        
        frontier.remove(new_node)
        nodes_found.add(new_node)
        for neighbor in G.neighbors(new_node):
            if neighbor not in nodes_found:
                frontier.add(neighbor)

    return G.subgraph(nodes_found).copy()


def test_index_building(G):
    print("\nBuilding Backbone Index...")
    I_list, GL = build_index(G, p=P, mmax=MMAX, mmin=MMIN, cutoff=CUTOFF)
    print(f"Backbone levels constructed: {len(I_list)}")
    print(f"Final Backbone: {GL.number_of_nodes()} nodes, {GL.number_of_edges()} edges")
    with open(RESULTS_FOLDER+"\\GL.pkl", "wb") as f:
        pickle.dump(GL, f)
    with open(RESULTS_FOLDER+"\\i_list.pkl", 'wb') as f:
        pickle.dump(I_list, f)

def test_query_processing(G, GL, I_list, s, t):
    print(f"\nExecuting Skyline Path Query from {s} to {t}...")
    results = backbone_skyline_query(G, GL, s, t, I_list)
    print(f"Skyline Results Found: {len(results)} non-dominated paths.")
    for i, (path, cost) in enumerate(results):
        print(f"  Path {i+1}: Cost {cost}")
    return results

def create_historical_data(G, GL, I_list, num_pairs=NUM_PAIRS):
    pairs = []
    nodes = list(G.nodes())
    for _ in range(num_pairs):
        s, t = random.sample(nodes, 2)
        results = backbone_skyline_query(G, GL, s, t, I_list)
        pairs.append((s, t, results))
    return pairs

if __name__ == "__main__":
    print(f"[1] Loading graph and extracting subgraph with {NNODES} nodes...") 
    G = load_oldenburg() # load_california(), or, load_san_joaquin()
    G_new = get_connected_subgraph_fast(G, NNODES)
    print(f"Subgraph: {G_new.number_of_nodes()} nodes, {G_new.number_of_edges()} edges")
    with open(os.path.join(RESULTS_FOLDER, "G0.pkl"), "wb") as f:
        pickle.dump(G_new, f)

    print(f"[2] Testing index building and query processing on subgraph...")
    test_index_building(G_new)
    
    with open(os.path.join(RESULTS_FOLDER, "G0.pkl"), "rb") as f:
        G0 = pickle.load(f)
    with open(os.path.join(RESULTS_FOLDER, "GL.pkl"), "rb") as f:
        GL = pickle.load(f)
    with open(os.path.join(RESULTS_FOLDER, "i_list.pkl"), 'rb') as f:
        I_list = pickle.load(f)
    s, t = random.sample(list(G0.nodes()), 2)
    results = test_query_processing(G0, GL, I_list, s, t)
    # print(results)

    print(f"[3] Creating historical query data for training...") 
    query_results = create_historical_data(G0, GL, I_list)
    data_to_save = {
        "graph": G0,
        "backbone": GL,
        "index": I_list,
        "queries": query_results
    }
    file_path = os.path.join(RESULTS_FOLDER, "query_results.pkl")
    with open(file_path, 'wb') as f:
        pickle.dump(data_to_save, f)

    print(f"[4] Augmenting data (Initial: {len(query_results)})...")
    augmented_results = augment_data(G, query_results)
    all_training_data = query_results + augmented_results
    print(f"Total training samples: {len(all_training_data)}")

    print(f"[5] Creating training instances...")
    dataset = []
    for s, t, paths in all_training_data:
        try:
            data = create_training_instance(G, s, t, paths)
            dataset.append(data)
        except Exception as e:
            continue
            
    if not dataset:
        print("Dataset is empty. Exiting.")
    else:
        train_loader = DataLoader(dataset, batch_size=1, shuffle=True)

        print(f"[6] Initializing and training SPGNN...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        model = SPGNN(in_channels=2, hidden_channels=8, out_channels=3)
        model.to(device)
        train_model(model, train_loader, train_loader, epochs=5, lr=0.01, device=device, results_folder=RESULTS_FOLDER)
        torch.save(model.state_dict(), RESULTS_FOLDER+"\\spgnn_weights.pth")

        print(f"[7] Running GNN-based inference query...")
        nodes = list(G0.nodes())
        s, t = random.sample(nodes, 2)
        results = gnn_inference_query(model, G0, GL, s, t, I_list, device=device)
        print(f"GNN found {len(results)} skyline paths between nodes {s} and {t}.")