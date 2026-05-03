import networkx as nx
import numpy as np
import random

def generate_synthetic_road_network(num_nodes=100, num_costs=3, grid_size=10):
    """
    Generate a synthetic road network (grid-like with some randomness).
    Nodes have 'lat' and 'lon'.
    Edges have 'costs' array of size num_costs.
    """

    G = nx.grid_2d_graph(grid_size, grid_size)
    G = nx.relabel_nodes(G, {node: i for i, node in enumerate(G.nodes())})

    if num_nodes != 100:
        pass

    for node in G.nodes():
        x, y = node // grid_size, node % grid_size
        G.nodes[node]['lat'] = x * 0.1
        G.nodes[node]['lon'] = y * 0.1

    for u, v in G.edges():
        costs = np.random.randint(1, 11, size=num_costs).astype(float)
        G.edges[u, v]['costs'] = costs

    return G

def get_dummy_training_data(G, num_queries=10, num_costs=3):
    """
    Generate dummy queries and placeholders for skyline path labels.
    """
    queries = []
    nodes = list(G.nodes())
    for _ in range(num_queries):
        s = random.choice(nodes)
        t = random.choice(nodes)
        if s == t: continue
        queries.append((s, t))
    
    return queries

if __name__ == "__main__":
    G = generate_synthetic_road_network(num_nodes=100, num_costs=3, grid_size=10)
    print(f"Generated graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    print(f"Sample node: {G.nodes[0]}")
    print(f"Sample edge costs: {G.edges[0, 1]['costs']}")
