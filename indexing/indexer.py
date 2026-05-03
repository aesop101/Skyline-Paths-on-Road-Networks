from .summarizer import remove_degree_1_nodes, aggressive_summarization
from .clustering import creation_of_dense_clusters, generate_skyline_labels, generate_skyline_labels_for_deg_1
import networkx as nx

def stitch_labels(labels_s1, labels_s2, C_tilde):
    """
    Helper to stitch Stage 1 labels  to Stage 2 backbone targets.
    """
    labels_stitched = {}
    backbone_nodes = set().union(*C_tilde.values())
    
    for v, label_dict in labels_s1.items():
        stitched_v = {}
        for w, paths in label_dict.items():
            if w in backbone_nodes:
                # Target is in the current backbone
                stitched_v[w] = paths
            elif w in labels_s2:
                # Target w was removed in Stage 2, redirect to backbone
                for new_w, paths_to_new_w in labels_s2[w].items():
                    combined_paths = []
                    for p1 in paths:
                        for p2 in paths_to_new_w:
                            combined_paths.append(p1 + p2[1:])
                    stitched_v[new_w] = combined_paths
        labels_stitched[v] = stitched_v
    return labels_stitched

def build_index(G0, p=0.3, mmax=300, mmin=100, cutoff=30):
    """
    Index construction.
    """
    Gi = G0.copy()
    I_list = {}
    i = 0
    total_edges_G0 = G0.number_of_edges()
    
    while True:

        # To remove degree-1 nodes
        abstracted_G, removed_nodes_s1, removed_edges_s1 = remove_degree_1_nodes(Gi)
        labels_s1 = generate_skyline_labels_for_deg_1(Gi, removed_nodes_s1, removed_edges_s1)
        
        # Density-peak clustering & condensation
        C, C_tilde, removed_nodes_s2, removed_edges_s2 = creation_of_dense_clusters(
            abstracted_G, mmax=mmax, mmin=mmin, pind=p
        )
        labels_s2 = generate_skyline_labels(Gi, C, C_tilde, removed_edges_s2, cutoff=cutoff)
        
        # To stitch Stage 1 to Stage 2 Labels
        labels_stitched = stitch_labels(labels_s1, labels_s2, C_tilde)
  
        Ii = {}
        Ii.update(labels_stitched)
        Ii.update(labels_s2)  
        
        # Preparing Gi+1 (the backbone of Stage 2)
        Gi_next = abstracted_G.copy()
        all_removed_s2 = set([n for nodes in removed_nodes_s2.values() for n in nodes])
        Gi_next.remove_nodes_from(all_removed_s2)
        

        num_removed_edges = len(removed_edges_s1) + sum(len(e) for e in removed_edges_s2.values())
        if Gi_next.number_of_nodes() > 0 and num_removed_edges <= p * total_edges_G0:
            abstracted_G_v2, segment_dict, labels_s3 = aggressive_summarization(Gi_next)
            
            if len(labels_s3) > 0:
                Ii.update(labels_s3)
                Gi_next = abstracted_G_v2
        
        I_list[i] = Ii
        
        prev_node_count = Gi.number_of_nodes()
        Gi = Gi_next
        
        # Termination conditions
        if Gi.number_of_nodes() == prev_node_count or Gi.number_of_nodes() == 0:
            break
        if num_removed_edges >= p * total_edges_G0:
            break
            
        i += 1
        
    # Highest graph GL is the final Gi
    GL = Gi
    
    # TODO: landmark(GL) implementation
    
    return I_list, GL
