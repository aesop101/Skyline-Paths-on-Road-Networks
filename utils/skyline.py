import numpy as np
import random

def is_dominated_func(cost_a, cost_b):
    """
    To check if cost_a dominates cost_b.
    """
    return np.all(cost_a <= cost_b) and np.any(cost_a < cost_b)

def calculate_path_attributes(G, path):
    """
    To detect all numeric edge attributes and sum them along the path.
    Returns a numpy array representing the multidimensional cost vector.
    """
    if not path or len(path) < 2:
        random_edge = random.choice(list(G.edges()))
        data = G.get_edge_data(*random_edge)
        cost_keys = sorted([
            k for k, v in data.items() 
            if isinstance(v, (int, float, np.number)) and k not in ['edge_id', 'start_node_id', 'end_node_id']
        ])
        return np.array([0.0]*len(cost_keys)) if cost_keys else np.array([0.0])

    u, v = path[0], path[1]
    data = G.get_edge_data(u, v)

    #Identify numeric keys from the first edge
    cost_keys = sorted([
        k for k, v in data.items() 
        if isinstance(v, (int, float, np.number)) and k not in ['edge_id', 'start_node_id', 'end_node_id']
    ])
    
    if not cost_keys:
        # Fallback: check for 'costs' array if it exists
        if 'costs' in data and isinstance(data['costs'], (np.ndarray, list)):
            totals = np.zeros_like(data['costs'], dtype=np.float64)
            for i in range(len(path) - 1):
                edge_data = G.get_edge_data(path[i], path[i+1])
                if edge_data and 'costs' in edge_data:
                    totals += edge_data['costs']
            return totals
        # Fallback: hop count
        return np.array([float(len(path) - 1)])

    # Sum the identified numeric attributes
    totals = np.zeros(len(cost_keys), dtype=np.float64)
    for i in range(len(path) - 1):
        edge_data = G.get_edge_data(path[i], path[i+1])
        if edge_data:
            for idx, k in enumerate(cost_keys):
                totals[idx] += float(edge_data.get(k, 0.0))
                
    return totals

def filter_dominated_paths(current_paths):
    """
    Filter a list of (path, cost_vector) tuples to keep only the non-dominated set.
    """
    if not current_paths:
        return []
    
    skyline = []
    for i, (path_a, cost_a) in enumerate(current_paths):
        is_dominated = False
        new_skyline = []
        for j, (path_b, cost_b) in enumerate(skyline):
            if is_dominated_func(cost_b, cost_a):
                is_dominated = True
                break
            if is_dominated_func(cost_a, cost_b):
                continue
            new_skyline.append((path_b, cost_b))
        if not is_dominated:
            new_skyline.append((path_a, cost_a))
            skyline = new_skyline
            
    return skyline