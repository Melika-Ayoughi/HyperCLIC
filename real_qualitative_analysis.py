import re
import xlsxwriter
from pathlib import Path
DATASET_PATH = Path.home() / 'dataset'
from data_analysis_networkx import ego_parent_child_with_ids
import os
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
from devkit_tools.utils import load_json
from sklearn.metrics import confusion_matrix
import seaborn as sns


def save_samples_in_excel(folder_name="egoobject_hypericarl_val"):
    def find_image_paths(file_path, pattern):
        # Read the content of the file
        with open(file_path, 'r') as file:
            content = file.read()

        # Find all matches in the file content
        matches = re.findall(pattern, content)

        return matches

    # Define the regex pattern to match "image: images/xxx.jpg"
    image_paths = find_image_paths(f"../output/clvision-challenge-2022/baseline/{folder_name}/log.out", pattern=r'image:\s*(images/\S+\.jpg)')
    # the tensors saved are duplicate: load every ind // 2 files and concat all the tensors together for all 4 files
    for i in range(0, 316, 2):
        if i == 0:
            true_y = torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/true_y_{i}.pt", map_location=torch.device('cpu'))
            true_y_parents = torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/true_y_parents_{i}.pt", map_location=torch.device('cpu'))
            true_y_grandparents = torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/true_y_grandparents_{i}.pt", map_location=torch.device('cpu'))
            predicted_y = torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/predicted_y_{i}.pt" , map_location=torch.device('cpu'))
            predicted_y_parents = torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/predicted_y_parents_{i}.pt", map_location=torch.device('cpu'))
            predicted_y_grandparents = torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/predicted_y_grandparents_{i}.pt", map_location=torch.device('cpu'))
        else:
            true_y = torch.cat((true_y, torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/true_y_{i}.pt", map_location=torch.device('cpu'))), dim=0)
            true_y_parents = torch.cat((true_y_parents, torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/true_y_parents_{i}.pt", map_location=torch.device('cpu'))), dim=0)
            true_y_grandparents = torch.cat((true_y_grandparents, torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/true_y_grandparents_{i}.pt", map_location=torch.device('cpu'))), dim=0)
            predicted_y = torch.cat((predicted_y, torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/predicted_y_{i}.pt" , map_location=torch.device('cpu'))), dim=0)
            predicted_y_parents = torch.cat((predicted_y_parents, torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/predicted_y_parents_{i}.pt", map_location=torch.device('cpu'))), dim=0)
            predicted_y_grandparents = torch.cat((predicted_y_grandparents, torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/predicted_y_grandparents_{i}.pt", map_location=torch.device('cpu'))), dim=0)


    name_to_class_label = load_json("./json_files/name_to_class_label_roothighest.json")
    label_to_name = {label: name for name, label in name_to_class_label.items()}

    workbook = xlsxwriter.Workbook(f"../output/clvision-challenge-2022/baseline/{folder_name}/qualitative.xlsx")
    worksheet = workbook.add_worksheet()
    worksheet.write('A1', 'image')
    worksheet.write('B1', 'true_y')
    worksheet.write('C1', 'predicted_y')
    worksheet.write('D1', 'true_y_parents')
    worksheet.write('E1', 'predicted_y_parents')
    worksheet.write('F1', 'true_y_grandparent')
    worksheet.write('G1', 'predicted_y_grandparent')

    for ind, image_path in enumerate(image_paths):
        if ind % 20 != 0:
            continue
        worksheet.insert_image(f'A{ind + 2}', DATASET_PATH / image_path, {'x_scale': 0.2, 'y_scale': 0.2})
        worksheet.write(f'B{ind + 2}', label_to_name[true_y[ind].item()])
        worksheet.write(f'C{ind + 2}', label_to_name[predicted_y[ind].item()])
        worksheet.write(f'D{ind + 2}', label_to_name[true_y_parents[ind].item()])
        worksheet.write(f'E{ind + 2}', label_to_name[predicted_y_parents[ind].item()])
        worksheet.write(f'F{ind + 2}', label_to_name[true_y_grandparents[ind].item()])
        worksheet.write(f'G{ind + 2}', label_to_name[predicted_y_grandparents[ind].item()])
        if ind == 400:
            break
    workbook.close()


def save_confusion_matrix(folder_name="egoobject_icarl_val", level="instance"):  # level = instance, class, super-class
    # the tensors saved are duplicate: load every ind // 2 files
    for i in range(0, 316, 2):
        if i == 0:
            true_y = torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/true_y_{i}.pt", map_location=torch.device('cpu'))
            predicted_y = torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/predicted_y_{i}.pt", map_location=torch.device('cpu'))
        else:
            true_y = torch.cat((true_y, torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/true_y_{i}.pt", map_location=torch.device('cpu'))), dim=0)
            predicted_y = torch.cat((predicted_y, torch.load(f"../output/clvision-challenge-2022/checkpoints/{folder_name}/tensors/predicted_y_{i}.pt", map_location=torch.device('cpu'))), dim=0)

    name_to_class_label = load_json("./json_files/name_to_class_label_roothighest.json")
    # label_to_name = {label: name for name, label in name_to_class_label.items()}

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
    true_labels_wrong = true_y[true_y != predicted_y]
    predicted_labels_wrong = predicted_y[true_y != predicted_y]

    if level == "instance":
        confusion_matrix_ = np.zeros((1110, 1110))
        true_predicted = torch.concat((true_labels_wrong[:, None], predicted_labels_wrong[:, None]), dim=1)
        for i1, id1 in enumerate(node_order):
            for i2, id2 in enumerate(node_order):
                condition = (true_predicted[:, 0] == id1) & (true_predicted[:, 1] == id2)
                confusion_matrix_[i1][i2] = true_predicted[condition].shape[0]

        fig = plt.figure(figsize=(10, 8))
        df_cm = pd.DataFrame(confusion_matrix_, node_order, node_order)
        sns.set(font_scale=0.5)
        sns.heatmap(df_cm, cmap="gist_earth", xticklabels=False, yticklabels=False)
        plt.tick_params(left=False, bottom=False)
        fig.savefig(os.path.join(f"../output/clvision-challenge-2022/baseline/{folder_name}/", f"confusion_matrix_instances.png"))
        fig.savefig(os.path.join(f"../output/clvision-challenge-2022/baseline/{folder_name}/", f"confusion_matrix_instances.pdf"))
        plt.show()

        #  keep the wrong predictions
        # true_labels_wrong = true_y[true_y != predicted_y]
        # predicted_labels_wrong = predicted_y[true_y != predicted_y]
        # #todo why is the node order different in the visualization? should start from 1046,177,148
        # cm = confusion_matrix(true_labels_wrong, predicted_labels_wrong, labels=node_order)
        # fig = plt.figure(figsize=(10, 8))
        # sns.set(font_scale=0.1)
        # sns.heatmap(cm, cmap="Blues", xticklabels=node_order, yticklabels=node_order)
        # # sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')#, xticklabels=class_names, yticklabels=class_names)
        # plt.xlabel('Predicted')
        # plt.ylabel('Actual')
        # plt.title('Confusion Matrix Instance Level')
        # fig.savefig(os.path.join("../output/clvision-challenge-2022/baseline/egoobject_icarl_val/", f"instance_level_wrong.png"))
        # plt.show()

        # confusion_matrix_edge_distance = np.zeros((1110, 1110))
        # for i1, id1 in enumerate(node_order):
        #     for i2, id2 in enumerate(node_order):
        #         lca_node = nx.lowest_common_ancestor(g, id1, id2)
        #         distance = nx.shortest_path_length(g, source=lca_node, target=id1) + nx.shortest_path_length(g, source=lca_node, target=id2)
        #         confusion_matrix_edge_distance[i1][i2] = distance
        # fig = plt.figure(figsize=(10, 8))
        # df_cm = pd.DataFrame(confusion_matrix_edge_distance, node_order, node_order)
        # sns.set(font_scale=0.5)
        # sns.heatmap(df_cm)
        # fig.savefig(os.path.join("../output/clvision-challenge-2022/baseline/egoobject_icarl_val/", f"prototype_edge_distances.pdf"))
        # plt.show()

    elif level == "class":
        from devkit_tools.utils import get_parent
        parent_nodes_order = []
        for instance in node_order:
            if get_parent(g, instance) not in parent_nodes_order:
                parent_nodes_order.append(get_parent(g, instance))
            # print(f"instance: {instance} parent: {get_parent(g, instance)}")
        confusion_matrix_ = np.zeros((len(parent_nodes_order), len(parent_nodes_order)))
        true_class_label = np.array([get_parent(g, i.item()) for i in true_labels_wrong])
        predicted_class_label = np.array([get_parent(g, i.item()) for i in predicted_labels_wrong])
        true_predicted = np.concatenate((true_class_label[:, None], predicted_class_label[:, None]), axis=1)
        for i1, id1 in enumerate(parent_nodes_order):
            for i2, id2 in enumerate(parent_nodes_order):
                condition = (true_predicted[:, 0] == id1) & (true_predicted[:, 1] == id2)
                confusion_matrix_[i1][i2] = true_predicted[condition].shape[0]

        fig = plt.figure(figsize=(10, 8))
        df_cm = pd.DataFrame(confusion_matrix_, parent_nodes_order, parent_nodes_order)
        sns.set(font_scale=0.5)
        sns.heatmap(df_cm, cmap="gist_earth", xticklabels=False, yticklabels=False)
        plt.tick_params(left=False, bottom=False)
        fig.savefig(os.path.join(f"../output/clvision-challenge-2022/baseline/{folder_name}/", f"confusion_matrix_classes_gist.pdf"))
        plt.show()


if __name__ == "__main__":
    # save_samples_in_excel(folder_name="egoobject_hypericarl_val")
    save_confusion_matrix(folder_name="egoobject_hypericarl_val", level="class")