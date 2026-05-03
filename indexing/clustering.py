import networkx as nx
import numpy as np
from collections import deque
from itertools import combinations
import heapq
from utils.skyline import filter_dominated_paths, calculate_path_attributes

def calculate_node_cluster_coefficient(G, v):
    """
    Calculates the cluster coefficient for node v based on Definition 4.1.
    """
    n1st_v = set(G.neighbors(v))
    k = len(n1st_v)
    if k < 2:
        return 0.0
    
    n2nd_v = set()
    for nbr in n1st_v:
        for second_nbr in G.neighbors(nbr):
            if second_nbr != v and second_nbr not in n1st_v:
                n2nd_v.add(second_nbr)
    
    nv_com_pairs = set()
    for v_com in n2nd_v:
        convergent_neighbors = n1st_v.intersection(G.neighbors(v_com))
        if len(convergent_neighbors) >= 2:
            for u, w in combinations(convergent_neighbors, 2):
                nv_com_pairs.add(tuple(sorted((u, w))))
    
    return len(nv_com_pairs) / (k * (k - 1))

def calculate_all_cluster_coefficients(G):
    return {node: calculate_node_cluster_coefficient(G, node) for node in G.nodes()}

def find_noise_indicator_and_nodes(G, pind):
    n_nodes = G.number_of_nodes()
    if n_nodes == 0:
        return 0, []
        
    node_cardinalities = {}
    for v in G.nodes():
        n1st = set(G.neighbors(v))
        # n2nd = set().union(*(set(G.neighbors(nbr)) for nbr in n1st))
        n2nd = set()
        for nbr in n1st:
            for second_nbr in G.neighbors(nbr):
                if second_nbr != v and second_nbr not in n1st:
                    n2nd.add(second_nbr)
        two_hop_set = (n1st | n2nd) - {v}
        node_cardinalities[v] = len(two_hop_set)

    freq_map = {}
    for k in node_cardinalities.values():
        freq_map[k] = freq_map.get(k, 0) + 1

    sorted_k = sorted(freq_map.keys())
    L = [freq_map[k] for k in sorted_k]

    cumulative_nodes = 0
    target = pind * n_nodes
    noise_val = 0
    for i, freq in enumerate(L):
        cumulative_nodes += freq
        if cumulative_nodes > target:
            noise_val = sorted_k[i]
            break

    noise_nodes = [node for node, card in node_cardinalities.items() if card < noise_val]
    return noise_val, noise_nodes, node_cardinalities

def creation_of_dense_clusters(Gi, mmax, mmin, pind):
    noise_val, _, two_hop_cards = find_noise_indicator_and_nodes(Gi, pind)
    C = {0: set()} 
    visited = {node: False for node in Gi.nodes()}
    densities = calculate_all_cluster_coefficients(Gi)

    sorted_nodes = sorted(Gi.nodes(), key=lambda x: densities[x], reverse=True)

    for v in sorted_nodes:
        if visited[v]:
            continue
        if two_hop_cards[v] < noise_val:
            C[0].add(v)
            visited[v] = True
            continue

        j = len(C)
        Ci_j = set()
        q = [(-densities[v], v)]
        while q:
            neg_dens, vpop = heapq.heappop(q)
            if visited[vpop] and vpop not in C[0]:
                continue
            elif vpop in C[0]:
                C[0].remove(vpop)
            
            visited[vpop] = True
            Ci_j.add(vpop)
            for neighbor in Gi.neighbors(vpop):
                if len(Ci_j) < mmax and two_hop_cards[neighbor] >= noise_val: # and not visited[neighbor]:
                    heapq.heappush(q, (-densities[neighbor], neighbor))
        if Ci_j:
            C[j] = Ci_j

    C = merge_small_clusters_logic(Gi, C, mmin)

    C_tilde, delta_vi, delta_ei = {}, {}, {}
    for idx, cluster_nodes in C.items():
        if idx == 0 or len(cluster_nodes) < 2:
            C_tilde[idx] = cluster_nodes
            delta_vi[idx] = set()
            delta_ei[idx] = set()
            continue
            
        subgraph = Gi.subgraph(cluster_nodes).copy()
        for u, v, data in subgraph.edges(data=True):
            data['weight'] = -(Gi.degree(u) + Gi.degree(v))
        
        T = nx.minimum_spanning_tree(subgraph, weight='weight')
        boundary_nodes = {n for n in cluster_nodes if any(nbr not in cluster_nodes for nbr in Gi.neighbors(n))}
        
        temp_vi, temp_ei = set(), set()
        while True:
            to_remove = [n for n in subgraph.nodes() if subgraph.degree(n) == 1 and n not in boundary_nodes]
            if not to_remove: break
            for n in to_remove:
                temp_vi.add(n)
                edges = list(subgraph.edges(n))
                if edges: temp_ei.add(edges[0])
                subgraph.remove_node(n)
        
        C_tilde[idx] = set(subgraph.nodes())
        delta_vi[idx] = temp_vi
        delta_ei[idx] = temp_ei
    return C, C_tilde, delta_vi, delta_ei

def merge_small_clusters_logic(Gi, C, mmin):
    final_C = {0: C[0].copy()}
    large_clusters = {k: v for k, v in C.items() if k != 0 and len(v) >= mmin}
    small_clusters = [v for k, v in C.items() if k != 0 and len(v) < mmin]
    
    current_idx = 1
    cluster_map = {} # Maps old cluster ID to new final_C ID for large clusters
    for k, nodes in large_clusters.items():
        final_C[current_idx] = nodes
        for node in nodes:
            cluster_map[node] = current_idx
        current_idx += 1

    for cluster in small_clusters:
        # To count connections to each large cluster
        connectivity = {}
    
        for node in cluster:
            for neighbor in Gi.neighbors(node):
                if neighbor in cluster_map:
                    target_id = cluster_map[neighbor]
                    connectivity[target_id] = connectivity.get(target_id, 0) + 1
        
        if connectivity:
            # To find the neighbor cluster with the maximum shared edges
            best_neighbor = max(connectivity, key=connectivity.get)
            final_C[best_neighbor].update(cluster)
            for node in cluster:
                cluster_map[node] = best_neighbor
        else:
            # If no neighboring large cluster, move to noise
            final_C[0].update(cluster)
            
    return final_C


def generate_skyline_labels(G, C, C_tilde, delta_ei, cutoff=30):
    labels = {}
    for i in list(C.keys()):
        if i == 0: continue
        cluster_nodes = C[i]
        backbone_nodes = C_tilde.get(i, set())
        removed_edges = delta_ei.get(i, set())
        pruned_nodes = [n for n in cluster_nodes if n not in backbone_nodes]
        if not pruned_nodes or not removed_edges: continue

        cluster_local_graph = nx.Graph()
        for edge in removed_edges:
            u, v = edge[0], edge[1]
            if G.has_node(u): cluster_local_graph.add_node(u, **G.nodes[u])
            if G.has_node(v): cluster_local_graph.add_node(v, **G.nodes[v])
            if G.has_edge(u, v): cluster_local_graph.add_edge(u, v, **G.get_edge_data(u, v))
        
        for v in pruned_nodes:
            if v not in cluster_local_graph: continue
            v_labels = {}
            targetable_backbone = backbone_nodes.intersection(nx.descendants(cluster_local_graph, v) | {v})
            for w in targetable_backbone:
                if v == w: continue
                skyline_set = get_skyline_paths_for_node_pair(cluster_local_graph, v, w, cutoff)
                if skyline_set:
                    v_labels[w] = skyline_set
            if v_labels: labels[v] = v_labels
    return labels

def generate_skyline_labels_for_deg_1(G, removed_deg_1_nodes, removed_deg_1_edges):
    labels = {}
    cluster_local_graph = nx.Graph()
    for edge in removed_deg_1_edges:
        u, v = edge[0], edge[1]
        if G.has_node(u): cluster_local_graph.add_node(u, **G.nodes[u])
        if G.has_node(v): cluster_local_graph.add_node(v, **G.nodes[v])
        if G.has_edge(u, v): cluster_local_graph.add_edge(u, v, **G.get_edge_data(u, v))

    removed_set = set(removed_deg_1_nodes)
    target_nodes = [n for n in cluster_local_graph.nodes() if n not in removed_set]
    if not target_nodes: return {}

    for v in removed_set:
        if v not in cluster_local_graph: continue 
        try:
            _, path = nx.multi_source_dijkstra(cluster_local_graph, sources=target_nodes, target=v)
            labels[v] = {path[::-1][-1]: [path[::-1]]}
        except (nx.NetworkXNoPath, nx.NodeNotFound): continue  
    return labels

def get_skyline_paths_for_node_pair(G, vs, vt, cutoff):
    if vs not in G or vt not in G: return []
    try:
        all_paths = list(nx.all_simple_paths(G, source=vs, target=vt, cutoff=cutoff))
    except (nx.NetworkXNoPath, nx.NodeNotFound): return []
    results = []
    for p in all_paths:
        results.append((p, calculate_path_attributes(G, p)))
    skyline = filter_dominated_paths(results)
    return [path for path, vector in skyline]