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

from devkit_tools.utils import load_json, save_json, unpickle


if __name__ == '__main__':
    complicated_tree = True

    # Generate tree:
    core50_tree = nx.DiGraph()
    if complicated_tree:
        core50_tree_edges = [("root", "artifact"),
                             ("artifact", "instrument"),
                             ("artifact", "marker"),
                             ("instrument", "scissor"),
                             ("instrument", "device"),
                             ("instrument", "equipment"),
                             ("instrument", "container"),
                             ("device", "plug_adapter"),
                             ("device", "remote_control"),
                             ("device", "light_bulb"),
                             ("equipment", "mobile_phone"),
                             ("equipment", "ball"),
                             ("container", "can"),
                             ("container", "glass"),
                             ("container", "cup"),
                             ("light_bulb", "light_bulb1"),
                             ("light_bulb", "light_bulb2"),
                             ("light_bulb", "light_bulb3"),
                             ("light_bulb", "light_bulb4"),
                             ("light_bulb", "light_bulb5"),
                             ("can", "can1"),
                             ("can", "can2"),
                             ("can", "can3"),
                             ("can", "can4"),
                             ("can", "can5"),
                             ("cup", "cup1"),
                             ("cup", "cup2"),
                             ("cup", "cup3"),
                             ("cup", "cup4"),
                             ("cup", "cup5"),
                             ("mobile_phone", "mobile_phone1"),
                             ("mobile_phone", "mobile_phone2"),
                             ("mobile_phone", "mobile_phone3"),
                             ("mobile_phone", "mobile_phone4"),
                             ("mobile_phone", "mobile_phone5"),
                             ("remote_control", "remote_control1"),
                             ("remote_control", "remote_control2"),
                             ("remote_control", "remote_control3"),
                             ("remote_control", "remote_control4"),
                             ("remote_control", "remote_control5"),
                             ("plug_adapter", "plug_adapter1"),
                             ("plug_adapter", "plug_adapter2"),
                             ("plug_adapter", "plug_adapter3"),
                             ("plug_adapter", "plug_adapter4"),
                             ("plug_adapter", "plug_adapter5"),
                             ("marker", "marker1"),
                             ("marker", "marker2"),
                             ("marker", "marker3"),
                             ("marker", "marker4"),
                             ("marker", "marker5"),
                             ("scissor", "scissor1"),
                             ("scissor", "scissor2"),
                             ("scissor", "scissor3"),
                             ("scissor", "scissor4"),
                             ("scissor", "scissor5"),
                             ("ball", "ball1"),
                             ("ball", "ball2"),
                             ("ball", "ball3"),
                             ("ball", "ball4"),
                             ("ball", "ball5"),
                             ("glass", "glass1"),
                             ("glass", "glass2"),
                             ("glass", "glass3"),
                             ("glass", "glass4"),
                             ("glass", "glass5"),
                             ]
    else:
        core50_tree_edges = [("root", "household"),
                             ("root", "electronics"),
                             ("root", "personal"),
                             ("household", "lightning"),
                             ("household", "container"),
                             ("electronics", "devices"),
                             ("electronics", "accessories"),
                             ("personal", "stationary"),
                             ("personal", "recreation"),
                             ("lightning", "light_bulb"),
                             ("container", "can"),
                             ("container", "cup"),
                             ("devices", "mobile_phone"),
                             ("devices", "remote_control"),
                             ("accessories", "plug_adapter"),
                             ("stationary", "marker"),
                             ("stationary", "scissor"),
                             ("recreation", "ball"),
                             ("recreation", "glass"),
                             ("light_bulb", "light_bulb1"),
                             ("light_bulb", "light_bulb2"),
                             ("light_bulb", "light_bulb3"),
                             ("light_bulb", "light_bulb4"),
                             ("light_bulb", "light_bulb5"),
                             ("can", "can1"),
                             ("can", "can2"),
                             ("can", "can3"),
                             ("can", "can4"),
                             ("can", "can5"),
                             ("cup", "cup1"),
                             ("cup", "cup2"),
                             ("cup", "cup3"),
                             ("cup", "cup4"),
                             ("cup", "cup5"),
                             ("mobile_phone", "mobile_phone1"),
                             ("mobile_phone", "mobile_phone2"),
                             ("mobile_phone", "mobile_phone3"),
                             ("mobile_phone", "mobile_phone4"),
                             ("mobile_phone", "mobile_phone5"),
                             ("remote_control", "remote_control1"),
                             ("remote_control", "remote_control2"),
                             ("remote_control", "remote_control3"),
                             ("remote_control", "remote_control4"),
                             ("remote_control", "remote_control5"),
                             ("plug_adapter", "plug_adapter1"),
                             ("plug_adapter", "plug_adapter2"),
                             ("plug_adapter", "plug_adapter3"),
                             ("plug_adapter", "plug_adapter4"),
                             ("plug_adapter", "plug_adapter5"),
                             ("marker", "marker1"),
                             ("marker", "marker2"),
                             ("marker", "marker3"),
                             ("marker", "marker4"),
                             ("marker", "marker5"),
                             ("scissor", "scissor1"),
                             ("scissor", "scissor2"),
                             ("scissor", "scissor3"),
                             ("scissor", "scissor4"),
                             ("scissor", "scissor5"),
                             ("ball", "ball1"),
                             ("ball", "ball2"),
                             ("ball", "ball3"),
                             ("ball", "ball4"),
                             ("ball", "ball5"),
                             ("glass", "glass1"),
                             ("glass", "glass2"),
                             ("glass", "glass3"),
                             ("glass", "glass4"),
                             ("glass", "glass5"),
                             ]

    core50_tree.add_edges_from(core50_tree_edges)
    nouns = [(child, parent) for parent, child in nx.transitive_closure(core50_tree).edges()]
    df = pd.DataFrame(nouns)
    df['weight'] = 1

    # Generate closures:
    if complicated_tree:
        df.to_csv('core50_complicated_closure.csv', index=False)
    else:
        df.to_csv('core50_closure.csv', index=False)
    # TODO: open the csv closure file and remove the column names and save as tsv in the entailment code /data/maxn

    # Generate parent-child for hierarchical metrics
    # from data_analysis_networkx import core50_parent_child_with_ids as parent_child
    # def generate_core50_parent_child(tree_name="core50", tree=core50_tree, tree_edges=core50_tree_edges):
    from avalanche.benchmarks.datasets.core50.core50 import CORe50Dataset
    core_data = CORe50Dataset(root="/scratch-shared/XXXX-6/core50/", mini=False)
    idx_to_name = core_data.labels2names["nc"][0]

    name_to_idx_leafs = {v: k for k, v in idx_to_name.items()}
    name_to_idx_leafs["root"] = 50

    # Prepare mapping dictionary
    mapping = {}
    unused_id = 51  # Start assigning from this ID

    for node in core50_tree.nodes:
        if node in name_to_idx_leafs.keys():  # If node is in the mapping dictionary
            mapping[name_to_idx_leafs[node]] = node
            print(f"node:{node}, id: {name_to_idx_leafs[node]}")
        else:  # Assign new ID to remaining nodes
            mapping[unused_id] = node
            print(f"node:{node}, id: {unused_id}")
            unused_id += 1

    name_to_id = {v: k for k, v in mapping.items()}
    parent_child_with_ids = []
    for parent, child in core50_tree_edges:
        parent_child_with_ids.append([name_to_id[parent], name_to_id[child]])
        print(f"{name_to_id[parent], name_to_id[child]}")

    tree_name = "core50"
    if complicated_tree:
        tree_name += "_complicated"
    save_json(parent_child_with_ids, f"./json_files/{tree_name}_nc_run0_parent_child.json")
    save_json(name_to_id, f"./json_files/{tree_name}_nc_run0_name_to_id.json")

    #TODO: run entailment code with the closure and generate the prototypes
    #TODO: go to data_analysis_networkx and run prototypes_distances_core50 or prototypes_distances_core50_complicated