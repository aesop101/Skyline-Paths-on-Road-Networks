from utils.skyline import filter_dominated_paths, calculate_path_attributes
import networkx as nx
import numpy as np
import heapq

def update_skyline_costs(new_cost, existing_costs):
    """
    Helper to update a set of non-dominated cost vectors.
    Returns (is_dominated, updated_list)
    """
    is_dominated = False
    new_skyline = []
    for c in existing_costs:
        if np.all(c <= new_cost) and np.any(c < new_cost):
            is_dominated = True
            break
        if np.all(new_cost <= c) and np.any(new_cost < c):
            continue
        new_skyline.append(c)
    
    if not is_dominated:
        new_skyline.append(new_cost)
    return is_dominated, new_skyline

def m_bbs(G, S_front, D_front, G_original):
    """
    Multi-source Best-First Search on the backbone graph GL.
    S_front: {node: [(path_s_to_node, cost)]}
    D_front: {node: [(path_t_to_node, cost)]}
    """
    pq = []
    # S_front nodes are the starting points on the backbone
    for node, paths in S_front.items():
        if node in G:
            for p, c in paths:
                # Using sum of costs as a simple heuristic for priority
                heapq.heappush(pq, (float(np.sum(c)), node, p, c))
    
    results = []
    # node_skyline stores non-dominated costs found so far at each node in the final backbone graph
    node_skyline = {n: [] for n in G.nodes()}

    final_skyline_costs = []

    while pq:
        curr_sum, u, p, c = heapq.heappop(pq)
        
        # CHECK: if this path is already dominated at node u
        is_dom, updated_costs = update_skyline_costs(c, node_skyline[u])
        if is_dom:
            continue
        node_skyline[u] = updated_costs
        
        # CHECK: if this path is already dominated by a complete s-t path
        if any(np.all(fc <= c) and np.any(fc < c) for fc in final_skyline_costs):
            continue

        # If u is in the destination frontier, it is a candidate s-t path
        if u in D_front:
            for p_t_u, c_t_u in D_front[u]:
                full_path = p + p_t_u[::-1][1:]
                full_cost = calculate_path_attributes(G_original, full_path)
                
                results.append((full_path, full_cost))
                _, final_skyline_costs = update_skyline_costs(full_cost, final_skyline_costs)

        # Exploring neighbors in the backbone graph
        for v in G.neighbors(u):
            if v in p:
                continue # Simple cycle avoidance
            
            edge_data = G.get_edge_data(u, v)
            cost_keys = sorted([
                k for k, v in edge_data.items() 
                if isinstance(v, (int, float, np.number)) and k not in ['edge_id', 'start_node_id', 'end_node_id']
            ])    
            e_cost = np.array([edge_data.get(k) for k in cost_keys])
            
            new_p = p + [v]
            new_c = c + e_cost
            heapq.heappush(pq, (float(np.sum(new_c)), v, new_p, new_c))
            
    return filter_dominated_paths(results)

def backbone_skyline_query(G_original, G_backbone, s, t, I_list):
    """
    Skyline Query processing algorithm.
    """
    if s not in G_original or t not in G_original:
        return []

    S = {s: [([s], calculate_path_attributes(G_original, [s]))]}
    D = {t: [([t], calculate_path_attributes(G_original, [t]))]}
    R = []

    # 1. Expand Forward Frontier S through labels
    for level_idx in sorted(I_list.keys()):
        level_data = I_list[level_idx]
        new_S = S.copy()
        for sh in list(S.keys()):
            if sh in level_data:
                for h, paths_sh_h in level_data[sh].items():
                    combined = []
                    for p_s_sh, _ in S[sh]:
                        for p_sh_h in paths_sh_h:
                            full_path = p_s_sh + p_sh_h[1:]
                            cost = calculate_path_attributes(G_original, full_path)
                            combined.append((full_path, cost))
                        
                    if h == t:
                        R.extend(combined)
                    else:
                        if h not in new_S:
                            new_S[h] = []
                        new_S[h].extend(combined)
                        new_S[h] = filter_dominated_paths(new_S[h])
        S = new_S
        print(f"DEBUG: Level {level_idx} Forward Frontier (S) size: {len(S)}")

    # 2. Expand Backward Frontier D through labels
    for level_idx in sorted(I_list.keys()):
        level_data = I_list[level_idx]
        new_D = D.copy()
        for dh in list(D.keys()):
            if dh in level_data:
                for h, paths_dh_h in level_data[dh].items():
                    combined = []
                    for p_t_dh, _ in D[dh]:
                        for p_dh_h in paths_dh_h:
                            full_path = p_t_dh + p_dh_h[1:]
                            cost = calculate_path_attributes(G_original, full_path)
                            combined.append((full_path, cost))
                        
                    if h == s:
                        R.extend(combined)
                    elif h in S:
                        # Meeting point
                        for p_s_h, _ in S[h]:
                            for p_t_h, _ in combined:
                                full_path = p_s_h + p_t_h[::-1][1:]
                                cost = calculate_path_attributes(G_original, full_path)
                                R.append((full_path, cost))
                    else:
                        if h not in new_D:
                            new_D[h] = []
                        new_D[h].extend(combined)
                        new_D[h] = filter_dominated_paths(new_D[h])
        D = new_D
        print(f"DEBUG: Level {level_idx} Backward Frontier (D) size: {len(D)}")

    # 3. Final Search on Backbone Graph GL using m_BBS
    # Filter frontiers to only include nodes present in the final backbone
    S_backbone = {n: paths for n, paths in S.items() if n in G_backbone}
    D_backbone = {n: paths for n, paths in D.items() if n in G_backbone}
    
    print(f"DEBUG: S_backbone nodes: {list(S_backbone.keys())}")
    print(f"DEBUG: D_backbone nodes: {list(D_backbone.keys())}")
    print(f"DEBUG: G_backbone has {G_backbone.number_of_nodes()} nodes.")
    
    if S_backbone and D_backbone:
        backbone_results = m_bbs(G_backbone, S_backbone, D_backbone, G_original)
        print(f"DEBUG: m_bbs found {len(backbone_results)} paths.")
        R.extend(backbone_results)

    return filter_dominated_paths(R)
