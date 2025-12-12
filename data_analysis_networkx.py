# This code is to create the CIFAR100 hierarchy.
# Source of hierarchy: https://github.com/edwin-yan/hierarchical_classification/blob/master/CIFAR100_helper.py
# Source of code: XXXX-1

import os
from os.path import expanduser

import copy
import geoopt
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sn
import torch

from avalanche.benchmarks.datasets import CIFAR100
from devkit_tools.utils import load_json, save_json, unpickle


def check_ego_networkx():
    hierarchy = load_json("./json_files/all_edges.json")
    ego_tree = nx.DiGraph(hierarchy)
    print("Graph is a tree:", nx.is_tree(ego_tree))
    print("Graph is weakly connected:", nx.is_weakly_connected(ego_tree))
    print("# of weakly connected components:", nx.number_weakly_connected_components(ego_tree))   # 1
    print("Weakly connected components:", list(nx.weakly_connected_components(ego_tree)))
    print("Root node:", [n for n, d in ego_tree.in_degree() if d == 0])  # Root node: entity.n.01
    nx.draw(ego_tree)
    plt.show()


# child to parent relationships:
fine_id_coarse_id = {0: 4, 1: 1, 2: 14, 3: 8, 4: 0, 5: 6,
                     6: 7, 7: 7, 8: 18, 9: 3, 10: 3, 11: 14,
                     12: 9, 13: 18, 14: 7, 15: 11, 16: 3, 17: 9,
                     18: 7, 19: 11, 20: 6, 21: 11, 22: 5, 23: 10,
                     24: 7, 25: 6, 26: 13, 27: 15, 28: 3, 29: 15,
                     30: 0, 31: 11, 32: 1, 33: 10, 34: 12, 35: 14,
                     36: 16, 37: 9, 38: 11, 39: 5, 40: 5, 41: 19,
                     42: 8, 43: 8, 44: 15, 45: 13, 46: 14, 47: 17,
                     48: 18, 49: 10, 50: 16, 51: 4, 52: 17, 53: 4,
                     54: 2, 55: 0, 56: 17, 57: 4, 58: 18, 59: 17,
                     60: 10, 61: 3, 62: 2, 63: 12, 64: 12, 65: 16,
                     66: 12, 67: 1, 68: 9, 69: 19, 70: 2, 71: 10,
                     72: 0, 73: 1, 74: 16, 75: 12, 76: 9, 77: 13,
                     78: 15, 79: 13, 80: 16, 81: 19, 82: 2, 83: 4,
                     84: 6, 85: 19, 86: 5, 87: 5, 88: 8, 89: 19,
                     90: 18, 91: 1, 92: 2, 93: 15, 94: 6, 95: 0,
                     96: 17, 97: 8, 98: 14, 99: 13}

coarse_id_ultra_id = {0: 0, 1: 4, 2: 1, 3: 2, 4: 1, 5: 2, 6: 2, 7: 3, 8: 4, 9: 6, 10: 6,
                      11: 4, 12: 0, 13: 3, 14: 0, 15: 4, 16: 0, 17: 6, 18: 5, 19: 5}

ultra_ids = set(coarse_id_ultra_id.values())
# The final hierarchy will be stored in a list named "hierarchy"
# Each element in the list will be like [id1, id2],
# while the first element is the more fine-grained one and the second element is the more coarse grained one.

child_parents = []

for k, v in fine_id_coarse_id.items():

    child_parents.append([k, v + len(fine_id_coarse_id)])

for k, v in coarse_id_ultra_id.items():

    child_parents.append([k + len(fine_id_coarse_id), v + len(fine_id_coarse_id) + len(coarse_id_ultra_id)])

for u in ultra_ids:

    child_parents.append([u + len(fine_id_coarse_id) + len(coarse_id_ultra_id),
                      len(fine_id_coarse_id) + len(coarse_id_ultra_id) + len(ultra_ids)])

parent_child = [edge[::-1] for edge in child_parents]
# root: 127
# level 1: 120-126
# level 2: 100-119
# level 3 (categories): 0-99

def get_cifar100_transitives():
    g = nx.DiGraph(parent_child)
    print("Graph is a tree:", nx.is_tree(g))
    print("Graph is weakly connected:", nx.is_weakly_connected(g))
    # weakly connected = subgraph of the original graph where all vertices are connected to each other by some path
    print("# of weakly connected components:", nx.number_weakly_connected_components(g))   # 1
    print("Weakly connected components:", list(nx.weakly_connected_components(g)))
    print("Root node:", [n for n, d in g.in_degree() if d == 0])  # Root node: [127]
    nx.draw(g)
    plt.show()
    h = g.copy()
    h.remove_node(127)
    print("# of weakly connected components:", nx.number_weakly_connected_components(h))  # 7
    print("testing whether the tree/hierarchy is correct!")

    nouns = [(child, parent) for parent, child in nx.transitive_closure(g).edges()]
    df = pd.DataFrame(nouns)
    df['weight'] = 1
    df.to_csv('cifar100_closure.csv', index=False)


def build_ego_hierarchy_with_ids():
    ego_parent_child = load_json("./json_files/all_edges.json")
    g = nx.DiGraph(ego_parent_child)
    print("Graph is a tree:", nx.is_tree(g))
    print("Graph is weakly connected:", nx.is_weakly_connected(g))
    # weakly connected = subgraph of the original graph where all vertices are connected to each other by some path
    print("# of weakly connected components:", nx.number_weakly_connected_components(g))  # 1
    print("Weakly connected components:", list(nx.weakly_connected_components(g)))
    print("Root node:", [n for n, d in g.in_degree() if d == 0])  # Root node: ['entity.n.01']
    nx.draw(g)
    plt.show()


    instance_id_to_class_label = load_json("./json_files/instance_id_to_class_label.json")
    label_to_id = copy.deepcopy(instance_id_to_class_label)

    # id = len(label_to_id) #1110
    id = 1664
    bfs = nx.bfs_tree(g, 'entity.n.01')
    for node in bfs.nodes():
        if node not in instance_id_to_class_label.keys():
            label_to_id[node] = id
            # id += 1
            id -= 1

    ego_parent_child_with_ids = []
    for edge in ego_parent_child:
        ego_parent_child_with_ids.append([label_to_id[edge[0]], label_to_id[edge[1]]])

    save_json(label_to_id, "./json_files/name_to_class_label_roothighest.json")
    save_json(ego_parent_child_with_ids, "./json_files/parent_child_ego_roothighest.json")

    g = nx.DiGraph(ego_parent_child_with_ids)
    print("Graph is a tree:", nx.is_tree(g))
    print("Graph is weakly connected:", nx.is_weakly_connected(g))
    # weakly connected = subgraph of the original graph where all vertices are connected to each other by some path
    print("# of weakly connected components:", nx.number_weakly_connected_components(g))  # 1
    print("Weakly connected components:", list(nx.weakly_connected_components(g)))
    print("Root node:", [n for n, d in g.in_degree() if d == 0])  # Root node: ['entity.n.01']
    nx.draw(g)
    plt.show()


ego_parent_child_with_ids = load_json("./json_files/parent_child_ego_roothighest.json")
core50_parent_child_with_ids = load_json("./json_files/core50_nc_run0_parent_child.json")
core50_complicated_parent_child_with_ids = load_json("./json_files/core50_complicated_nc_run0_parent_child.json")
openloris_parent_child_with_ids = load_json("./json_files/openloris_parent_child.json")


def prototypes_distances():

    train_set = CIFAR100(
        expanduser("~") + "/.avalanche/data/cifar100/",
        train=True,
        download=True,
    )
    idx_to_class = {id: cls for cls, id in train_set.class_to_idx.items()}

    # chkpnt = torch.load("./embeddings/poincare/cifar100/basic/nouns.bin.best")
    # chkpnt = torch.load("./embeddings/poincare/cifar100/constrained/nouns.bin.best")
    chkpnt = unpickle(f'./embeddings/entailment/cifar100_entailment_dim64_2000p_0e_epochs')
    # all_prototypes = torch.load("./embeddings/entailment/cifar100_tejaswi")
    # all_prototypes = torch.load("./embeddings/entailment/cifar100_pascal_epoch1500")
    # all_prototypes = torch.from_numpy(np.load("./embeddings/entailment/max_prototypes.npy"))[0:100]
    # all_prototypes = all_prototypes.cpu()

    prototype_labels = chkpnt['objects']
    prototype_embeddings = torch.from_numpy(chkpnt['embeddings'])
    indices_prototypes = torch.zeros(100)
    for class_lbl in range(100):
        indices_prototypes[class_lbl] = prototype_labels.index(str(class_lbl))

    all_prototypes = prototype_embeddings[indices_prototypes.long()]
    manifold = geoopt.PoincareBallExact()
    dists = manifold.dist(all_prototypes[:, None, :], all_prototypes)
    upper_triangle = dists[np.triu_indices(100)]
    counts, bins = np.histogram(upper_triangle)
    plt.stairs(counts, bins)
    plt.show()

    g = nx.DiGraph(parent_child)
    dfs = nx.dfs_tree(g, 127)
    node_order = []
    for node in dfs.nodes():
        if node == 127:
            print(f"{node}")
        elif node >= 120 and node < 127:
            print(f"         {node}")
        elif node >= 100 and node < 120:
            print(f"                    {node}")
        elif node < 100:
            print(f"                             {idx_to_class[node]}")
            node_order.append(node)

    confusion_matrix = np.zeros((100, 100))
    for i1, id1 in enumerate(node_order):
        for i2, id2 in enumerate(node_order):
            confusion_matrix[i1][i2] = dists[id1][id2]

    fig = plt.figure(figsize=(10, 8))
    df_cm = pd.DataFrame(confusion_matrix, node_order, node_order)
    sn.set(font_scale=0.5)
    sn.heatmap(df_cm)
    fig.savefig(os.path.join("", f"prototypes_distances_entailment_2000_0epoch.pdf"))
    plt.clf()


    confusion_matrix_edge_distance = np.zeros((100, 100))
    g = nx.DiGraph(parent_child)
    for i1, id1 in enumerate(node_order):
        for i2, id2 in enumerate(node_order):
            lca_node = nx.lowest_common_ancestor(g, id1, id2)
            distance = nx.shortest_path_length(g, source=lca_node, target=id1) + nx.shortest_path_length(g, source=lca_node, target=id2)
            confusion_matrix_edge_distance[i1][i2] = distance
    fig = plt.figure(figsize=(10, 8))
    df_cm = pd.DataFrame(confusion_matrix_edge_distance, node_order, node_order)
    sn.set(font_scale=0.5)
    sn.heatmap(df_cm)
    fig.savefig(os.path.join("", f"prototype_edge_distances.pdf"))
    plt.clf()

    fig = plt.figure(figsize=(10, 8))
    df_cm = pd.DataFrame(confusion_matrix_edge_distance-confusion_matrix, node_order, node_order)
    sn.set(font_scale=0.5)
    sn.heatmap(df_cm)
    fig.savefig(os.path.join("", f"prototype_difference.pdf"))
    plt.clf()


def prototypes_distances_core50(tree, all_prototypes=None, prototype_file_name="core50_entailment_dim64_150"):
    # instances + classes are in instance_name_to_class_id
    instance_name_to_class_id = load_json("./json_files/core50_nc_run0_name_to_id.json")
    # filter only instances and reverse the order:
    class_id_to_instance_name = {lbl: inst for inst, lbl in instance_name_to_class_id.items() if inst[-1].isdigit()}

    if all_prototypes is None:
        chkpnt = unpickle(f'../embeddings/entailment/core50/pickle_files/{prototype_file_name}')
        prototype_labels = chkpnt['objects']
        prototype_embeddings = chkpnt['embeddings']

        indices_prototypes = torch.zeros(50)
        for class_id in range(50):
            indices_prototypes[class_id] = prototype_labels.index(class_id_to_instance_name[class_id])
        all_prototypes = prototype_embeddings[indices_prototypes.long()]
        all_prototypes = torch.from_numpy(all_prototypes)
        torch.save(all_prototypes, f"../embeddings/entailment/core50/{prototype_file_name}")
    else:
        all_prototypes = torch.load(f'../embeddings/entailment/core50/{prototype_file_name}')

    manifold = geoopt.PoincareBallExact()
    dists = manifold.dist(all_prototypes[:, None, :], all_prototypes)
    upper_triangle = dists[np.triu_indices(len(all_prototypes))]
    counts, bins = np.histogram(upper_triangle)
    fig = plt.figure(figsize=(10, 8))
    plt.stairs(counts, bins)
    fig.savefig(os.path.join("", f"../output/visualizations/{prototype_file_name}_histogram_distances.pdf"))
    plt.clf()

    # useless because we don't know which node is in which level.
    g = nx.DiGraph(tree)
    dfs = nx.dfs_tree(g, "root")
    node_order = []
    for node in dfs.nodes():
        if node == "root":
            print(f"{node}")
        elif node in ["household", "electronics", "personal"]:
            print(f"         {node}")
        # like "glass1":
        elif node[-1].isdigit():
            print(f"                        {node}")
            node_order.append(node)
        # like "glass":
        else:
            print(f"                {node}")

    name_to_id = {name: id for id, name in class_id_to_instance_name.items()}
    confusion_matrix = np.zeros((50, 50))
    for i1, name1 in enumerate(node_order):
        for i2, name2 in enumerate(node_order):
            confusion_matrix[i1][i2] = dists[name_to_id[name1]][name_to_id[name2]]

    fig = plt.figure(figsize=(10, 8))
    df_cm = pd.DataFrame(confusion_matrix, node_order, node_order)
    sn.set(font_scale=0.1)
    sn.heatmap(df_cm, cmap="gist_earth")
    fig.savefig(os.path.join("", f"../output/visualizations/{prototype_file_name}_distances.pdf"))
    plt.clf()


def prototypes_distances_openloris(tree, all_prototypes=None, prototype_file_name="openloris_entailment_dim10_150_50"):
    num_classes = 69
    # instances + classes are in instance_name_to_class_id
    instance_name_to_class_id = load_json("./json_files/openloris_name_to_id.json")
    # filter only instances and reverse the order:
    class_id_to_instance_name = {lbl: inst for inst, lbl in instance_name_to_class_id.items() if inst[-1].isdigit()}

    if all_prototypes is None:
        chkpnt = unpickle(f'../embeddings/entailment/openloris/pickle_files/{prototype_file_name}')
        prototype_labels = chkpnt['objects']
        prototype_embeddings = chkpnt['embeddings']

        indices_prototypes = torch.zeros(num_classes)
        for class_id in range(num_classes):
            indices_prototypes[class_id] = prototype_labels.index(class_id_to_instance_name[class_id])
        all_prototypes = prototype_embeddings[indices_prototypes.long()]
        all_prototypes = torch.from_numpy(all_prototypes)
        torch.save(all_prototypes, f"../embeddings/entailment/openloris/{prototype_file_name}")
    else:
        all_prototypes = torch.load(f'../embeddings/entailment/openloris/{prototype_file_name}')

    manifold = geoopt.PoincareBallExact()
    dists = manifold.dist(all_prototypes[:, None, :], all_prototypes)
    upper_triangle = dists[np.triu_indices(len(all_prototypes))]
    counts, bins = np.histogram(upper_triangle)
    fig = plt.figure(figsize=(10, 8))
    plt.stairs(counts, bins)
    fig.savefig(os.path.join("", f"../output/visualizations/{prototype_file_name}_histogram_distances.pdf"))
    plt.clf()

    # useless because we don't know which node is in which level.
    g = nx.DiGraph(tree)
    dfs = nx.dfs_tree(g, "root")
    node_order = []
    for node in dfs.nodes():
        # like "glass1":
        if node[-1].isdigit():
            print(f"{node}")
            node_order.append(node)

    name_to_id = {name: id for id, name in class_id_to_instance_name.items()}
    confusion_matrix = np.zeros((num_classes, num_classes))
    for i1, name1 in enumerate(node_order):
        for i2, name2 in enumerate(node_order):
            confusion_matrix[i1][i2] = dists[name_to_id[name1]][name_to_id[name2]]

    fig = plt.figure(figsize=(10, 8))
    df_cm = pd.DataFrame(confusion_matrix, node_order, node_order)
    sn.set(font_scale=0.1)
    sn.heatmap(df_cm, cmap="gist_earth")
    fig.savefig(os.path.join("", f"../output/visualizations/{prototype_file_name}_distances.pdf"))
    plt.clf()


def prototypes_distances_core50_complicated(tree, prototype_file_name="core50_complicated_entailment_dim64_150_150"):

    chkpnt = unpickle(f'../embeddings/entailment/core50/pickle_files/{prototype_file_name}')
    prototype_labels = chkpnt['objects']
    prototype_embeddings = chkpnt['embeddings']

    # instances + classes are in instance_name_to_class_id
    instance_name_to_class_id = load_json("./json_files/core50_complicated_nc_run0_name_to_id.json")

    # filter only instances and reverse the order:
    class_id_to_instance_name = {lbl: inst for inst, lbl in instance_name_to_class_id.items() if inst[-1].isdigit()}

    indices_prototypes = torch.zeros(50)
    for class_id in range(50):
        indices_prototypes[class_id] = prototype_labels.index(class_id_to_instance_name[class_id])
    all_prototypes = prototype_embeddings[indices_prototypes.long()]
    all_prototypes = torch.from_numpy(all_prototypes)
    torch.save(all_prototypes, f"../embeddings/entailment/core50/{prototype_file_name}")

    manifold = geoopt.PoincareBallExact()
    dists = manifold.dist(all_prototypes[:, None, :], all_prototypes)
    upper_triangle = dists[np.triu_indices(len(all_prototypes))]
    counts, bins = np.histogram(upper_triangle)
    fig = plt.figure(figsize=(10, 8))
    plt.stairs(counts, bins)
    fig.savefig(os.path.join("", f"../output/visualizations/{prototype_file_name}_histogram_distances.pdf"))
    plt.clf()

    # useless because we don't know which node is in which level.
    g = nx.DiGraph(tree)
    dfs = nx.dfs_tree(g, "root")
    node_order = []
    for node in dfs.nodes():
        # like "glass1":
        if node[-1].isdigit():
            print(f"{node}")
            node_order.append(node)

    name_to_id = {name: id for id, name in class_id_to_instance_name.items()}
    confusion_matrix = np.zeros((50, 50))
    for i1, name1 in enumerate(node_order):
        for i2, name2 in enumerate(node_order):
            confusion_matrix[i1][i2] = dists[name_to_id[name1]][name_to_id[name2]]

    fig = plt.figure(figsize=(10, 8))
    df_cm = pd.DataFrame(confusion_matrix, node_order, node_order)
    sn.set(font_scale=0.1)
    sn.heatmap(df_cm, cmap="gist_earth")
    fig.savefig(os.path.join("", f"../output/visualizations/{prototype_file_name}_distances.pdf"))
    plt.clf()


def prototypes_distances_egoobjects(all_prototypes, file_name):
    manifold = geoopt.PoincareBallExact()
    dists = manifold.dist(all_prototypes[:, None, :], all_prototypes)
    upper_triangle = dists[np.triu_indices(len(all_prototypes))]
    counts, bins = np.histogram(upper_triangle)
    plt.stairs(counts, bins)
    plt.show()

    # useless because we don't know which node is in which level.
    g = nx.DiGraph(ego_parent_child_with_ids)
    dfs = nx.dfs_tree(g, 1664)
    node_order = []
    for node in dfs.nodes():
        if node == 1664:
            print(f"{node}")
        elif node > 1110:
            print(f"         {node}")
        elif node < 1110:
            print(f"                    {node}")
            node_order.append(node)

    confusion_matrix = np.zeros((1110, 1110))
    for i1, id1 in enumerate(node_order):
        for i2, id2 in enumerate(node_order):
            confusion_matrix[i1][i2] = dists[id1][id2]

    fig = plt.figure(figsize=(10, 8))
    df_cm = pd.DataFrame(confusion_matrix, node_order, node_order)
    sn.set(font_scale=0.1)
    sn.heatmap(df_cm, cmap="gist_earth")
    fig.savefig(os.path.join("", f"{file_name}.png"))
    plt.clf()


def visualize_teng_prototypes():

    # chkpnt = torch.load("./embeddings/teng/cone_kinetics_300.pth")
    # chkpnt = torch.load("./embeddings/teng/cone_activity_net300.pth")
    chkpnt = torch.load("./embeddings/teng/cone_moments_300.pth")

    def get_son2parent(csv_path):
        son2parent = dict()
        with open(csv_path, 'r') as fp:
            lines = fp.readlines()
            for line in lines:
                if line[-1] == '\n':
                    line = line[:-1]
                tmp_list = line.split(',')
                for i in range(len(tmp_list) - 2):  # ignore last digit.
                    key, value = tmp_list[i], tmp_list[i + 1]
                    son2parent[key] = value
        if '' in son2parent.keys():
            del son2parent['']
        return son2parent

    # son2parent = get_son2parent('./embeddings/teng/kinetics_depth.csv')
    # son2parent = get_son2parent('./embeddings/teng/activity_net_depth.csv')
    son2parent = get_son2parent('./embeddings/teng/moments_depth.csv')

    parent_son = []
    for k, v in son2parent.items():
        parent_son.append([str(v), str(k)])

    g = nx.DiGraph(parent_son)
    print("Graph is a tree:", nx.is_tree(g))
    print("Graph is weakly connected:", nx.is_weakly_connected(g))
    # weakly connected = subgraph of the original graph where all vertices are connected to each other by some path
    print("# of weakly connected components:", nx.number_weakly_connected_components(g))  # 1
    print("Weakly connected components:", list(nx.weakly_connected_components(g)))
    print("Root node:", [n for n, d in g.in_degree() if d == 0])  # Root node: ['entity.n.01']
    print("Leaf nodes:", [n for n, d in g.out_degree() if d == 0])
    leaf_nodes = [n for n, d in g.out_degree() if d == 0]

    prototype_labels = chkpnt['objects']
    prototype_embeddings = chkpnt['embeddings']
    indices_prototypes = torch.zeros(len(leaf_nodes))
    nodename_to_index = {}
    for class_lbl, node in enumerate(leaf_nodes):
        indices_prototypes[class_lbl] = prototype_labels.index(node)
        nodename_to_index[node] = class_lbl

    all_prototypes = prototype_embeddings[indices_prototypes.long()]
    manifold = geoopt.PoincareBallExact()
    dists = manifold.dist(all_prototypes[:, None, :], all_prototypes)
    upper_triangle = dists[np.triu_indices(100)]
    counts, bins = np.histogram(upper_triangle.cpu())
    plt.stairs(counts, bins)
    plt.show()

    dfs = nx.dfs_tree(g, "Root")
    node_order = []
    for node in dfs.nodes():
        if node in leaf_nodes:
            node_order.append(node)

    confusion_matrix = np.zeros((len(leaf_nodes), len(leaf_nodes)))
    for i1, id1 in enumerate(node_order):
        for i2, id2 in enumerate(node_order):
            confusion_matrix[i1][i2] = dists[nodename_to_index[id1]][nodename_to_index[id2]]

    fig = plt.figure(figsize=(10, 8))
    df_cm = pd.DataFrame(confusion_matrix, node_order, node_order)
    sn.set(font_scale=0.1)
    sn.heatmap(df_cm)
    fig.savefig(os.path.join("", f"teng_prototypes_distances2_moments.pdf"))
    plt.clf()
    plt.close()


def separate_prototypes(prototypes, epochs=1500, lr=0.1):
    from torch import nn
    import torch.nn.functional as F
    import torch.optim as optim

    nprot = nn.Parameter(F.normalize(prototypes, p=2, dim=1))
    optimizer = optim.SGD([nprot], lr=lr, momentum=0.9)
    for i in range(epochs):
        product = torch.matmul(nprot, nprot.t()) + 1
        product -= 2. * torch.diag(torch.diag(product))
        loss = product.max(dim=1)[0].mean()
        loss.backward()
        optimizer.step()
        nprot = nn.Parameter(F.normalize(nprot, p=2, dim=1))
        optimizer = optim.SGD([nprot], lr=lr, momentum=0.9)
        cossim = torch.mm(nprot, nprot.t())
        if i % 10 == 0:
           print(i, torch.histogram(cossim, 10))
    # exit()
    return nprot.data

if __name__ == '__main__':
    prototypes = torch.from_numpy(np.load("./embeddings/entailment/egoobject_64_max.npy"))
    prototypes_distances_egoobjects(prototypes[0:1110], "egoobject_64_max")
    prototypes = separate_prototypes(prototypes, epochs=100)
    prototypes = prototypes * 0.9
    prototypes_distances_egoobjects(prototypes[0:1110], "egoobject_64_max_separated")
    torch.save(prototypes[0:1110], "./embeddings/entailment/egoobject_64_max_separated")

    build_ego_hierarchy_with_ids()

    prototype_type = "max" # max, tejaswi, pascal
    dataset = "ego_object" # ego_object, cifar100
    # dataset = "cifar100"
    if dataset == "cifar100":
        if prototype_type == "pascal":
            prototypes = torch.from_numpy(np.load("./embeddings/entailment/tejaswi_prototypes.zip")["cifar_prototypes_hyp_dim64"]).float()
            prototypes = separate_prototypes(prototypes)
            prototypes = prototypes.cuda() * 0.9 # scale_factor = 0.9
            torch.save(prototypes, "./embeddings/entailment/cifar100_pascal_epoch1500")
        elif prototype_type == "tejaswi":
            prototypes = torch.from_numpy(np.load("./embeddings/entailment/tejaswi_prototypes.zip")["cifar_prototypes_hyp_dim64"]).float()
            prototypes = prototypes.cuda() * 0.9
            torch.save(prototypes, "./embeddings/entailment/cifar100_tejaswi")
        elif prototype_type == "max":
            prototypes = torch.from_numpy(np.load("./embeddings/entailment/max_prototypes.npy"))
            prototypes = separate_prototypes(prototypes)
            prototypes = prototypes.cuda() * 0.95
            torch.save(torch.from_numpy(prototypes[0:100]), "./embeddings/entailment/cifar100_max_separated")
            # all_prototypes = torch.load("./embeddings/entailment/cifar100_max").to("cuda:0")
    elif dataset =="ego_object":

        def load_sort_prototypes():
            # chkpnt = torch.load('./embeddings/poincare/dim64/nouns.bin.best')
            chkpnt = unpickle('./embeddings/entailment/egoobject_entailment_dim64_150_150')
            prototype_labels = chkpnt['objects']
            prototype_embeddings = chkpnt['embeddings']
            instance_id_to_class_label = load_json("./json_files/instance_id_to_class_label.json")
            class_label_to_instance_id = {lbl: inst for inst, lbl in instance_id_to_class_label.items()}

            indices_prototypes = torch.zeros(1110)
            for class_lbl in range(1110):
                indices_prototypes[class_lbl] = prototype_labels.index(class_label_to_instance_id[class_lbl])
            all_prototypes = prototype_embeddings[indices_prototypes.long()]
            torch.save(all_prototypes, "./embeddings/entailment/egoobject_entailment_dim64_150_150")

        load_sort_prototypes()

        # all_prototypes = torch.load("./embeddings/poincare/egoobject_poincare_dim64")
        all_prototypes = torch.from_numpy(torch.load("./embeddings/entailment/egoobject_entailment_dim64_150_50_separated_lr1_500e"))
        prototypes_distances_egoobjects(all_prototypes, "ego_prototypes_distances_entailment_latest____")

        all_prototypes = separate_prototypes(all_prototypes, epochs=5000)
        all_prototypes = all_prototypes * 0.95
        prototypes_distances_egoobjects(all_prototypes, "ego_prototypes_distances_entailment_separated")
        torch.save(all_prototypes, "./embeddings/entailment/egoobject_entailment_dim64_150_150_separated")

        if prototype_type == "poincare_normalized":
            all_prototypes = torch.nn.functional.normalize(all_prototypes, p=2, dim=1)
            all_prototypes = all_prototypes.cuda() * 0.95
            prototypes_distances_egoobjects(all_prototypes, "ego_prototypes_distances_poincare_normalized")
            torch.save(all_prototypes, "./embeddings/poincare/egoobject_poincare_normalized")
        elif prototype_type == "poincare_separated":
            all_prototypes = separate_prototypes(all_prototypes)
            all_prototypes = all_prototypes.cuda() * 0.95
            prototypes_distances_egoobjects(all_prototypes, "egoobject_poincare_separated")
    elif dataset == "core50":
        prototypes_distances_core50()
    prototypes_distances()
    # visualize_teng_prototypes()



# all_prototypes = torch.from_numpy(torch.load("./embeddings/entailment/egoobject_entailment_dim64_150_50"))
# all_prototypes = torch.nn.functional.normalize(all_prototypes, p=2, dim=1)
# all_prototypes = all_prototypes * 0.95
# prototypes_distances_egoobjects(all_prototypes, "egoobject_entailment_dim64_150_50_normalized")
# torch.save(all_prototypes, "./embeddings/poincare/egoobject_entailment_dim64_150_50_normalized")
#
#
# all_prototypes = torch.from_numpy(torch.load("./embeddings/entailment/egoobject_entailment_dim64_150_50"))
# all_prototypes = separate_prototypes(all_prototypes, lr=1)
# all_prototypes = all_prototypes * 0.95
# torch.save(all_prototypes, "./embeddings/entailment/egoobject_entailment_dim64_150_50_separated_lr1_1500e")
# prototypes_distances_egoobjects(all_prototypes, "egoobject_entailment_dim64_150_50_separated_lr1_1500e")
#
# all_prototypes = torch.from_numpy(torch.load("./embeddings/entailment/egoobject_entailment_dim64_150_50"))
# all_prototypes = separate_prototypes(all_prototypes, lr=1, epochs=3000)
# all_prototypes = all_prototypes * 0.95
# torch.save(all_prototypes, "./embeddings/entailment/egoobject_entailment_dim64_150_50_separated_lr1_3000e")
# prototypes_distances_egoobjects(all_prototypes, "egoobject_entailment_dim64_150_50_separated_lr1_3000e")
