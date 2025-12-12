import json
import pickle
import torch


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f)


def unpickle(file):
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='latin1')
    return dict


def get_parent(graph, node):
    # try:
    return list(graph.predecessors(node))[0]
    # except Exception as e:
    #     print(f"Error {e} occurred")
    #     print(f"node was {node}")
    #     return 0


def get_grandparent(graph, node):
    # try:
    return get_parent(graph, get_parent(graph, node))
    # except Exception as e:
    #     print(f"Error {e} occurred")
    #     print(f"node was {node}")
    #     return 0


def clip(input_vector, r=1.5):
    input_norm = torch.norm(input_vector, dim=-1)
    min_norm = torch.clamp(float(r)/input_norm, max=1)
    return min_norm[:, None] * input_vector


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)