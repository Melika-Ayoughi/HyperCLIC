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

    # Generate tree:
    openloris_tree = nx.DiGraph()
    openloris_tree_edges = [("root", "artifact"),
                            ("artifact", "instrumentality"),
                            ("instrumentality", "device"),
                            ("instrumentality", "implement"),
                            ("instrumentality", "container"),
                            ("device", "instrument"),
                            ("instrument", "knife"),
                            ("instrument", "glasses"),
                            ("instrument", "thermometer"),
                            ("device", "plug"),
                            ("device", "stapler"),
                            ("implement", "tool"),
                            ("tool", "cutting implement"),
                            ("cutting implement", "scissors"),
                            ("cutting implement", "paper_cutter"),
                            ("tool", "corkscrew"),
                            ("implement", "pot"),
                            ("implement", "cottonswab"),
                            ("implement", "pencil"),
                            ("container", "vessel"),
                            ("vessel", "bottle"),
                            ("vessel", "ladle"),
                            ("container", "plasticbag"),
                            ("container", "bowl"),
                            ("container", "cup"),
                            ("artifact", "toy"),
                            ("artifact", "cushion"),
                            ("artifact", "mask"),
                            ("knife", "knife_01"),
                            ("glasses", "glasses_01"),
                            ("glasses", "glasses_02"),
                            ("glasses", "glasses_03"),
                            ("glasses", "glasses_04"),
                            # ("glasses", "swimming_glasses"),
                            # ("swimming_glasses", "swimming_glasses_01"),
                            ("thermometer", "thermometer_01"),
                            ("thermometer", "thermometer_02"),
                            ("thermometer", "thermometer_03"),
                            ("plug", "plug_01"),
                            ("plug", "plug_02"),
                            ("plug", "plug_03"),
                            ("plug", "plug_04"),
                            ("stapler", "stapler_01"),
                            ("stapler", "stapler_02"),
                            ("stapler", "stapler_03"),
                            ("scissors", "scissors_01"),
                            ("scissors", "scissors_02"),
                            ("scissors", "scissors_03"),
                            ("paper_cutter", "paper_cutter_01"),
                            ("paper_cutter", "paper_cutter_02"),
                            ("paper_cutter", "paper_cutter_03"),
                            ("paper_cutter", "paper_cutter_04"),
                            ("corkscrew", "corkscrew_01"),
                            ("pot", "pot_01"),
                            ("cottonswab", "cottonswab_01"),
                            ("cottonswab", "cottonswab_02"),
                            ("pencil", "pencil_01"),
                            ("pencil", "pencil_02"),
                            ("pencil", "pencil_03"),
                            ("pencil", "pencil_04"),
                            ("pencil", "pencil_05"),
                            ("bottle", "bottle_01"),
                            ("bottle", "bottle_02"),
                            ("bottle", "bottle_03"),
                            ("bottle", "bottle_04"),
                            ("ladle", "ladle_01"),
                            ("ladle", "ladle_02"),
                            ("ladle", "ladle_03"),
                            ("ladle", "ladle_04"),
                            ("plasticbag", "plasticbag_01"),
                            ("plasticbag", "plasticbag_02"),
                            ("plasticbag", "plasticbag_03"),
                            ("bowl", "bowl_01"),
                            ("bowl", "bowl_02"),
                            ("bowl", "bowl_03"),
                            ("bowl", "bowl_04"),
                            ("bowl", "bowl_05"),
                            ("cup", "cup_01"),
                            ("cup", "cup_02"),
                            ("cup", "cup_03"),
                            ("cup", "cup_04"),
                            ("cup", "cup_05"),
                            ("cup", "cup_06"),
                            ("cup", "cup_07"),
                            ("cup", "cup_08"),
                            # ("cup", "cup_09"),
                            ("cup", "cup_10"),
                            ("toy", "toy_01"),
                            ("toy", "toy_02"),
                            ("toy", "toy_03"),
                            ("toy", "toy_04"),
                            ("toy", "toy_05"),
                            ("cushion", "cushion_01"),
                            ("cushion", "cushion_02"),
                            ("cushion", "cushion_03"),
                            ("mask", "mask_01"),
                            ("mask", "mask_02"),
                            ("mask", "mask_03"),
                            ("mask", "mask_04"),
                            ("mask", "mask_05"),
                            ]
    openloris_tree.add_edges_from(openloris_tree_edges)
    nouns = [(child, parent) for parent, child in nx.transitive_closure(openloris_tree).edges()]
    df = pd.DataFrame(nouns)
    df['weight'] = 1
    df.to_csv('openloris_closure.csv', index=False)
    # TODO: open the csv closure file and remove the column names and save as tsv in the entailment code /data/maxn

    # open /scratch-shared/XXXX-6/openloris/batches_filelists/domain/iros/train_batch_00.txt
    # open /scratch-shared/XXXX-6/openloris/batches_filelists/domain/iros/test.txt
    # they have this format: train/illumination/segment2/mask_01/color-229.jpg 33
    file_path = "/scratch-shared/XXXX-6/openloris/batches_filelists/domain/iros/train_batch_00.txt"

    id_to_label = {}
    with open(file_path, 'r') as file:
        for line in file:
            # Split each line into path and number
            path, key = line.strip().split()
            value = path.split('/')[3]
            id_to_label[int(key)] = value
    id_to_label[24] = "glasses_01"  # fixing: 24: 'swimming_glasses_01',
    label_to_id = {v: k for k, v in id_to_label.items()}
    label_to_id = dict(sorted(label_to_id.items()))

    label_to_id["root"] = 69
    unused_id = 70  # Start assigning from this ID
    for node in openloris_tree.nodes:
        if node not in label_to_id.keys():
            label_to_id[node] = unused_id
            unused_id += 1

    parent_child_with_ids = []
    for parent, child in openloris_tree_edges:
        parent_child_with_ids.append([label_to_id[parent], label_to_id[child]])
        print(f"{label_to_id[parent], label_to_id[child]}")
    save_json(parent_child_with_ids, f"./json_files/openloris_parent_child.json")
    save_json(label_to_id, f"./json_files/openloris_name_to_id.json")

    # label_to_id:
    # {'bottle_01': 0,
    #  'bottle_02': 1,
    #  'bottle_03': 2,
    #  'bottle_04': 3,
    #  'bowl_01': 4,
    #  'bowl_02': 5,
    #  'bowl_03': 6,
    #  'bowl_04': 7,
    #  'bowl_05': 8,
    #  'corkscrew_01': 9,
    #  'cottonswab_01': 10,
    #  'cottonswab_02': 11,
    #  'cup_01': 12,
    #  'cup_02': 13,
    #  'cup_03': 14,
    #  'cup_04': 15,
    #  'cup_05': 16,
    #  'cup_06': 17,
    #  'cup_07': 18,
    #  'cup_08': 19,
    #  'cup_10': 20,
    #  'cushion_01': 21,
    #  'cushion_02': 22,
    #  'cushion_03': 23,
    #  'glasses_01': 24,
    #  'glasses_02': 25,
    #  'glasses_03': 26,
    #  'glasses_04': 27,
    #  'knife_01': 28,
    #  'ladle_01': 29,
    #  'ladle_02': 30,
    #  'ladle_03': 31,
    #  'ladle_04': 32,
    #  'mask_01': 33,
    #  'mask_02': 34,
    #  'mask_03': 35,
    #  'mask_04': 36,
    #  'mask_05': 37,
    #  'paper_cutter_01': 38,
    #  'paper_cutter_02': 39,
    #  'paper_cutter_03': 40,
    #  'paper_cutter_04': 41,
    #  'pencil_01': 42,
    #  'pencil_02': 43,
    #  'pencil_03': 44,
    #  'pencil_04': 45,
    #  'pencil_05': 46,
    #  'plasticbag_01': 47,
    #  'plasticbag_02': 48,
    #  'plasticbag_03': 49,
    #  'plug_01': 50,
    #  'plug_02': 51,
    #  'plug_03': 52,
    #  'plug_04': 53,
    #  'pot_01': 54,
    #  'scissors_01': 55,
    #  'scissors_02': 56,
    #  'scissors_03': 57,
    #  'stapler_01': 58,
    #  'stapler_02': 59,
    #  'stapler_03': 60,
    #  'thermometer_01': 61,
    #  'thermometer_02': 62,
    #  'thermometer_03': 63,
    #  'toy_01': 64,
    #  'toy_02': 65,
    #  'toy_03': 66,
    #  'toy_04': 67,
    #  'toy_05': 68,
    #  'root': 69,
    #  'artifact': 70,
    #  'instrumentality': 71,
    #  'device': 72,
    #  'implement': 73,
    #  'container': 74,
    #  'instrument': 75,
    #  'knife': 76,
    #  'glasses': 77,
    #  'thermometer': 78,
    #  'plug': 79,
    #  'stapler': 80,
    #  'tool': 81,
    #  'cutting implement': 82,
    #  'scissors': 83,
    #  'paper_cutter': 84,
    #  'corkscrew': 85,
    #  'pot': 86,
    #  'cottonswab': 87,
    #  'pencil': 88,
    #  'vessel': 89,
    #  'bottle': 90,
    #  'ladle': 91,
    #  'plasticbag': 92,
    #  'bowl': 93,
    #  'cup': 94,
    #  'toy': 95,
    #  'cushion': 96,
    #  'mask': 97}