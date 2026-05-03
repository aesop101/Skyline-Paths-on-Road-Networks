import networkx as nx
import numpy as np
from utils.skyline import calculate_path_attributes, is_dominated_func

def remove_degree_1_nodes(G: nx.Graph):
    """
    To iteratively remove all nodes with degree 1 and their associated edges.
    
    Returns
    -------
    abstracted_G : nx.Graph
        The remaining graph (the 2-core or empty graph).
    removed_nodes : list
        List of all nodes removed during the process.
    removed_edges : list of tuples
        List of all edges removed during the process.
    """
    abstracted_G = G.copy()
    removed_nodes = []
    removed_edges = []

    while True:
        leaves = [n for n in abstracted_G.nodes() if abstracted_G.degree(n) == 1]
        
        if not leaves:
            break
            
        for n in leaves:
            if abstracted_G.has_node(n) and abstracted_G.degree(n) == 1:
                current_edges = list(abstracted_G.edges(n))
                if current_edges:
                    other_node = current_edges[0][1] if current_edges[0][0] == n else current_edges[0][0]
                    removed_edges.extend(current_edges)
                    
                    removed_nodes.append(n)
                    abstracted_G.remove_node(n)
            
    return abstracted_G, removed_nodes, removed_edges



def identify_single_segments(G: nx.Graph) -> list:
    """
    To find all sequences of degree-2 nodes.
    Returns a list of node-ID lists representing each segment.
    """
    visited_internal = set()
    segments = []

    endpoints = [n for n in G.nodes() if G.degree(n) != 2]

    for start in endpoints:
        for nb in list(G.neighbors(start)):
            if G.degree(nb) == 2 and nb not in visited_internal:
                segment = [start, nb]
                prev, curr = start, nb
                while True:
                    nexts = [x for x in G.neighbors(curr) if x != prev]
                    if not nexts:
                        break
                    nxt = nexts[0]
                    segment.append(nxt)
                    if G.degree(nxt) != 2:
                        break 
                    visited_internal.add(curr)
                    prev, curr = curr, nxt

                if len(segment) >= 3:
                    for internal in segment[1:-1]:
                        visited_internal.add(internal)
                    segments.append(segment)

    return segments


# ─────────────────────────────────────────────────────────────
# 3. Aggressive Summarization
# ─────────────────────────────────────────────────────────────

def aggressive_summarization(G: nx.Graph):
    """
    To replace each single-segment with one summary edge whose cost is the
    element-wise sum of all edge costs along the segment.

    Returns
    -------
    abstracted_G  : graph with segments compressed
    segment_dict  : dict {(u, v): full_segment_node_list}
    """
    abstracted_G = G.copy()
    segment_dict = {}
    labels = {}

    segments = identify_single_segments(abstracted_G)

    for segment in segments:
        u, v = segment[0], segment[-1]

        if not abstracted_G.has_node(u) or not abstracted_G.has_node(v):
            continue

        total_cost = calculate_path_attributes(abstracted_G, segment)
        
        # To identify the numeric keys to update the new edge
        u_start, v_next = segment[0], segment[1]
        first_edge_data = abstracted_G.get_edge_data(u_start, v_next)
        cost_keys = sorted([
            k for k, val in first_edge_data.items() 
            if isinstance(val, (int, float, np.number)) and k not in ['edge_id', 'start_node_id', 'end_node_id']
        ])

        for idx, internal in enumerate(segment[1:-1]):
            # Path to u: segment from internal back to u
            path_to_u = list(segment[:idx+2][::-1])
            total_cost_to_u = calculate_path_attributes(G, path_to_u)
            # Path to v: segment from internal forward to v
            path_to_v = list(segment[idx+1:])
            total_cost_to_v = calculate_path_attributes(G, path_to_v)

            # Labels store a list of non-dominated paths
            if is_dominated_func(total_cost_to_u, total_cost_to_v):
                labels[internal] = {u: [path_to_u]}
            elif is_dominated_func(total_cost_to_v, total_cost_to_u):
                labels[internal] = {v: [path_to_v]}
            else:
                labels[internal] = {u: [path_to_u], v: [path_to_v]}

            if abstracted_G.has_node(internal):
                abstracted_G.remove_node(internal)

        # To avoid self-loops
        if u != v:
            new_edge_data = {}
            if cost_keys:
                for idx, k in enumerate(cost_keys):
                    new_edge_data[k] = total_cost[idx]
            else:
                new_edge_data['costs'] = total_cost

            if (u, v) in segment_dict:
                segment_uv, cost_uv = segment_dict[(u, v)]
                if is_dominated_func(cost_uv, total_cost):
                    pass
                elif is_dominated_func(total_cost, cost_uv):
                    abstracted_G.remove_edge(u, v)
                    abstracted_G.add_edge(u, v, **new_edge_data)
                    segment_dict[(u, v)] = (segment, total_cost)
            else:
                abstracted_G.add_edge(u, v, **new_edge_data)
                segment_dict[(u, v)] = (segment, total_cost)
    return abstracted_G, segment_dict, labels
