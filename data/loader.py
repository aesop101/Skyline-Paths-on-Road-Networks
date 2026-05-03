"""
loader.py — California Road Network Dataset Loader
====================================================
Reads nodes.csv and edges.csv from the california_road_network directory
and builds a NetworkX graph compatible with the rest of the skyline-gnn pipeline.

Schema
------
nodes.csv : node_id  longitude  latitude        (space-separated)
edges.csv : edge_id  start_node_id  end_node_id  l2_distance   (space-separated)

The l2_distance is treated as a single-cost edge attribute wrapped in a numpy
array so it stays compatible with the n-dimensional pipeline API.
"""

import os
import numpy as np
import networkx as nx
import pandas as pd

DATASET_DIR = os.path.dirname(__file__)


def load_california(dataset_dir: str = DATASET_DIR) -> nx.Graph:
    """
    Load the California Road Network from CSV files.

    Returns
    -------
    G : nx.Graph
        Undirected graph where:
          - node attributes: 'lat' (float), 'lon' (float)
          - edge attributes: 'costs' (np.ndarray, shape [1])
    """
    dataset_dir = os.path.join(dataset_dir, "california_road_network")
    nodes_path = os.path.join(dataset_dir, "nodes.csv")
    edges_path = os.path.join(dataset_dir, "edges.csv")

    # --- Load nodes ---
    # Header row uses commas; data rows use spaces — read data with whitespace sep,
    # then manually assign the correct column names from the header.
    with open(nodes_path, "r") as f:
        header_line = f.readline().strip()
    node_col_names = [c.strip() for c in header_line.split(",")]
    nodes_df = pd.read_csv(
        nodes_path, sep=r"\s+", engine="python", skiprows=1, header=None
    )
    nodes_df.columns = node_col_names

    # --- Load edges ---
    with open(edges_path, "r") as f:
        header_line = f.readline().strip()
    edge_col_names = [c.strip() for c in header_line.split(",")]
    edges_df = pd.read_csv(
        edges_path, sep=r"\s+", engine="python", skiprows=1, header=None
    )
    edges_df.columns = edge_col_names

    # --- Normalise node coordinates for GNN input ---
    lon_min, lon_max = nodes_df["longitude"].min(), nodes_df["longitude"].max()
    lat_min, lat_max = nodes_df["latitude"].min(), nodes_df["latitude"].max()

    def norm_lon(v):
        return (v - lon_min) / (lon_max - lon_min + 1e-8)

    def norm_lat(v):
        return (v - lat_min) / (lat_max - lat_min + 1e-8)

    # --- Build graph ---
    G = nx.Graph()

    for _, row in nodes_df.iterrows():
        nid = int(row["node_id"])
        G.add_node(
            nid,
            lat=float(row["latitude"]),
            lon=float(row["longitude"]),
            lat_norm=norm_lat(float(row["latitude"])),
            lon_norm=norm_lon(float(row["longitude"])),
        )

    for _, row in edges_df.iterrows():
        u = int(row["start_node_id"])
        v = int(row["end_node_id"])
        dist = float(row["l2_distance"])
        # Wrap cost in array so it's compatible with the n-dim pipeline
        G.add_edge(u, v, costs=np.array([dist], dtype=np.float32))

    print(
        f"[loader] California Road Network loaded: "
        f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
    )
    return G


def load_oldenburg(dataset_dir: str = DATASET_DIR) -> nx.Graph:
    """
    Load the Oldenburg Road Network from CSV files.

    Returns
    -------
    G : nx.Graph
        Undirected graph where:
          - node attributes: 'lat' (float), 'lon' (float)
          - edge attributes: 'costs' (np.ndarray, shape [1])
    """
    dataset_dir = os.path.join(dataset_dir, "oldenburg_road_network")
    nodes_path = os.path.join(dataset_dir, "nodes.csv")
    edges_path = os.path.join(dataset_dir, "edges.csv")

    # --- Load nodes ---
    # Header row uses commas; data rows use spaces — read data with whitespace sep,
    # then manually assign the correct column names from the header.
    with open(nodes_path, "r") as f:
        header_line = f.readline().strip()
    node_col_names = [c.strip() for c in header_line.split(",")]
    nodes_df = pd.read_csv(
        nodes_path, sep=r"\s+", engine="python", skiprows=1, header=None
    )
    nodes_df.columns = node_col_names

    # --- Load edges ---
    with open(edges_path, "r") as f:
        header_line = f.readline().strip()
    edge_col_names = [c.strip() for c in header_line.split(",")]
    edges_df = pd.read_csv(
        edges_path, sep=r"\s+", engine="python", skiprows=1, header=None
    )
    edges_df.columns = edge_col_names

    # --- Normalise node coordinates for GNN input ---
    lon_min, lon_max = nodes_df["x_coord"].min(), nodes_df["x_coord"].max()
    lat_min, lat_max = nodes_df["y_coord"].min(), nodes_df["y_coord"].max()

    def norm_lon(v):
        return (v - lon_min) / (lon_max - lon_min + 1e-8)

    def norm_lat(v):
        return (v - lat_min) / (lat_max - lat_min + 1e-8)

    # --- Build graph ---
    G = nx.Graph()

    for _, row in nodes_df.iterrows():
        nid = int(row["node_id"])
        G.add_node(
            nid,
            lat=float(row["y_coord"]),
            lon=float(row["x_coord"]),
            lat_norm=norm_lat(float(row["y_coord"])),
            lon_norm=norm_lon(float(row["x_coord"])),
        )

    for _, row in edges_df.iterrows():
        u = int(row["start_node_id"])
        v = int(row["end_node_id"])
        dist = float(row["l2_distance"])
        # Wrap cost in array so it's compatible with the n-dim pipeline
        G.add_edge(u, v, costs=np.array([dist], dtype=np.float32))

    print(
        f"[loader] Oldenburg Road Network loaded: "
        f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
    )
    return G

def load_san_joaquin(dataset_dir: str = DATASET_DIR) -> nx.Graph:
    """
    Load the San Joaquin Road Network from CSV files.

    Returns
    -------
    G : nx.Graph
        Undirected graph where:
          - node attributes: 'lat' (float), 'lon' (float)
          - edge attributes: 'costs' (np.ndarray, shape [1])
    """
    dataset_dir = os.path.join(dataset_dir, "san_joaquin_road_network")
    nodes_path = os.path.join(dataset_dir, "nodes.csv")
    edges_path = os.path.join(dataset_dir, "edges.csv")

    # --- Load nodes ---
    # Header row uses commas; data rows use spaces — read data with whitespace sep,
    # then manually assign the correct column names from the header.
    with open(nodes_path, "r") as f:
        header_line = f.readline().strip()
    node_col_names = [c.strip() for c in header_line.split(",")]
    nodes_df = pd.read_csv(
        nodes_path, sep=r"\s+", engine="python", skiprows=1, header=None
    )
    nodes_df.columns = node_col_names

    # --- Load edges ---
    with open(edges_path, "r") as f:
        header_line = f.readline().strip()
    edge_col_names = [c.strip() for c in header_line.split(",")]
    edges_df = pd.read_csv(
        edges_path, sep=r"\s+", engine="python", skiprows=1, header=None
    )
    edges_df.columns = edge_col_names

    # --- Normalise node coordinates for GNN input ---
    lon_min, lon_max = nodes_df["x_coord"].min(), nodes_df["x_coord"].max()
    lat_min, lat_max = nodes_df["y_coord"].min(), nodes_df["y_coord"].max()

    def norm_lon(v):
        return (v - lon_min) / (lon_max - lon_min + 1e-8)

    def norm_lat(v):
        return (v - lat_min) / (lat_max - lat_min + 1e-8)

    # --- Build graph ---
    G = nx.Graph()

    for _, row in nodes_df.iterrows():
        nid = int(row["node_id"])
        G.add_node(
            nid,
            lat=float(row["y_coord"]),
            lon=float(row["x_coord"]),
            lat_norm=norm_lat(float(row["y_coord"])),
            lon_norm=norm_lon(float(row["x_coord"])),
        )

    for _, row in edges_df.iterrows():
        u = int(row["start_node_id"])
        v = int(row["end_node_id"])
        dist = float(row["l2_distance"])
        # Wrap cost in array so it's compatible with the n-dim pipeline
        G.add_edge(u, v, costs=np.array([dist], dtype=np.float32))

    print(
        f"[loader] San Joaquin Road Network loaded: "
        f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
    )
    return G


def get_sample_queries(G: nx.Graph, n: int = 50, seed: int = 42) -> list:
    """
    Generate n random (source, target) query pairs from connected nodes.

    Parameters
    ----------
    G   : the road network graph
    n   : number of queries
    seed: random seed for reproducibility
    """
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    queries = []
    while len(queries) < n:
        s, t = rng.choice(nodes, size=2, replace=False).tolist()
        if nx.has_path(G, s, t):
            queries.append((s, t))
    return queries


if __name__ == "__main__":
    G = load_california()
    print(f"Sample node 0: {G.nodes[0]}")
    u, v = list(G.edges())[0]
    print(f"Sample edge ({u},{v}): {G.edges[u, v]}")
    queries = get_sample_queries(G, n=5)
    print(f"Sample queries: {queries}")
