import torch
import networkx as nx
from models.dataset_creation import create_training_instance
from queries.explorer import backbone_skyline_query
import numpy as np

def gnn_inference_query(model, G0, GL, s, t, I_list, device='cpu'):
    """
    SPQ query evaluation over SP-GNN model.
    """
    model.eval()
    model.to(device)
    
    data = create_training_instance(G0, s, t, [])
    data = data.to(device)
    
    with torch.no_grad():
        log_probs = model(data.x, data.edge_index, data.s_idx, data.t_idx)
        preds = log_probs.argmax(dim=1)
    
    v_sub_indices = (preds > 0).nonzero(as_tuple=True)[0].tolist()
    node_list = list(G0.nodes())
    v_sub = {node_list[i] for i in v_sub_indices}
    
    v_sub.add(s)
    v_sub.add(t)
    
    sample_edge_data = list(G0.edges(data=True))[0][2]
    cost_keys = sorted([
        k for k, val in sample_edge_data.items() 
        if isinstance(val, (int, float, np.number)) and k not in ['edge_id', 'start_node_id', 'end_node_id']
    ])
    final_v_sub = set()
    if cost_keys:
        for k in cost_keys:
            weight_fn = lambda u, v, d: float(d.get(k, 0.0))
            
            for node in v_sub:
                try:
                    path_s = nx.shortest_path(G0, source=node, target=s, weight=weight_fn)
                    final_v_sub.update(path_s)
                    path_t = nx.shortest_path(G0, source=node, target=t, weight=weight_fn)
                    final_v_sub.update(path_t)
                except nx.NetworkXNoPath:
                    continue
    else:
        if 'costs' in sample_edge_data:
            num_costs = len(sample_edge_data['costs'])
            for d in range(num_costs):
                weight_fn = lambda u, v, d_data: d_data.get('costs', [0.0])[d]
                for node in v_sub:
                    try:
                        path_s = nx.shortest_path(G0, source=node, target=s, weight=weight_fn)
                        final_v_sub.update(path_s)
                        path_t = nx.shortest_path(G0, source=node, target=t, weight=weight_fn)
                        final_v_sub.update(path_t)
                    except nx.NetworkXNoPath:
                        continue

    # TODO: implemnet BBS query over G by limiting search space to Vsub
    subgraph = G0.subgraph(final_v_sub)
    return backbone_skyline_query(G0, GL, s, t, I_list)