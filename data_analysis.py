import numpy as np
import matplotlib.pyplot as plt
import os
import nltk
import pandas
from nltk.corpus import wordnet
from devkit_tools.utils import save_json, load_json


# INSTANCES_HIERARCHY = load_json("./json_files/instances_hierarchy.json")
# MAINCATEGORY_TO_SYNSET = load_json("./json_files/category_to_synset.json")
# SYNSET_TO_MAINCATEGORY = load_json("./json_files/synset_to_category.json")


def hist():
    train_original = load_json("../../../project/XXXX-6/dataset/ego_objects_challenge_train_original.json")
    classes = [ann["instance_id"].split("_")[0] for ann in train_original["annotations"] if ann['id'] != 127172]

    class_to_instance = {}
    for cls in classes:
        if cls not in class_to_instance:
            class_to_instance[cls] = 1
        else:
            class_to_instance[cls] += 1

    fig = plt.figure(figsize=(10, 8))
    sorted_class_to_instance = sorted(class_to_instance.items(), key=lambda kv: kv[1], reverse=True)
    plt.bar(range(1110), height=[v for k, v in sorted_class_to_instance], color='#3DA4AB')
    # plt.xticks(bins[:-1], ind_sorted, rotation=90, fontsize=10)
    fig.savefig(os.path.join("", f"histogram_original.pdf"))
    plt.clf()


# classes = [ann["instance_id"].split("_")[0] for ann in train_original["annotations"]]
def creat_histogram(annotation_path, save_pdf_path, sort_order=None):
    annotations = load_json(annotation_path)
    classes = [ann["instance_id"].split("_")[0] for ann in annotations["annotations"] if ann['id'] != 127172]
    class_to_instance = {}
    for cls in classes:
        if cls not in class_to_instance:
            class_to_instance[cls] = 1
        else:
            class_to_instance[cls] += 1

    fig = plt.figure(figsize=(10, 8))

    sorted_class_to_instance = dict(sorted(class_to_instance.items(), key=lambda kv: kv[1], reverse=True))  # sort based on value
    if sort_order is None:
        plt.bar(range(1110), height=[v for k, v in sorted_class_to_instance.items()], color='#3DA4AB')
    else:
        plt.bar(range(1110), height=[sorted_class_to_instance[ind] for ind in sort_order], color='#3DA4AB')

    # plt.xticks(bins[:-1], ind_sorted, rotation=90, fontsize=10)
    fig.savefig(os.path.join("", f"{save_pdf_path}.pdf"))
    plt.clf()

    sorted_ind = [k for k in sorted_class_to_instance.keys()]
    return sorted_ind


def get_frequent_synset(synset_name):
    freq = -1
    for synset in wordnet.synsets(synset_name, pos=wordnet.NOUN):
        sums = sum(lemma.count() for lemma in synset.lemmas())
        if sums > freq:
            frequent_synset = synset
            freq = sums
    return frequent_synset


def add_all_edges_of_one_hypernym(hypernym_path, edges):
    father = None
    for child in hypernym_path:
        if father is None:
            father = child
            continue
        # print(f"{father}, {child}")
        if not isinstance(child, nltk.corpus.reader.wordnet.Synset):
            child_name = child
        else:
            child_name = child.name()
        if not isinstance(father, nltk.corpus.reader.wordnet.Synset):
            father_name = father
        else:
            father_name = father.name()
        edges.add((father_name, child_name))
        father = child

    return edges


def build_hierarchy(instances_hierarchy, path="./json_files/hierarchy.json"):
    if os.path.exists(path):
        return load_json(path)

    category_to_synset = {}

    train = load_json("../../../project/XXXX-6/dataset/train_.json")
    name_to_synset = load_json("./json_files/name_to_synset.json")

    categories_without_synset = set()
    edges = set()
    for cat in train["categories"]:
        synset_name = "_".join(cat['name'].split(" "))
        if cat['name'] == 'glove':
            print("what")
        # if len(wordnet.synsets(synset_name, pos=wordnet.NOUN)) == 0:
            # categories_without_synset.add(synset_name)

        if synset_name in name_to_synset:
            frequent_synset = wordnet.synset(name_to_synset[synset_name])
            category_to_synset[cat['name']] = name_to_synset[synset_name]
        else:
            # if synset_name not in categories_without_synset:
            # find most frequent synset
            frequent_synset = get_frequent_synset(synset_name)
            category_to_synset[cat['name']] = frequent_synset.name()

        # choose the hypernym with the shortest path to root
        min_hypernym_path = min(frequent_synset.hypernym_paths(), key=len)

        # find the minimum hypernym path that is a child of physical entity "if possible"
        if min_hypernym_path[1].name() != 'physical_entity.n.01':
            h_paths = [h_path for h_path in frequent_synset.hypernym_paths() if h_path[1].name() == 'physical_entity.n.01' ]
            if h_paths:
                min_hypernym_path = min(h_paths, key=len)

        if synset_name in ["Facial_tissue_holder", "XBox", "PlayStation", "Picnic_basket", "Nightstand",
                           "Infant_bed", "High_heels", "Dog_bed", "Bathroom_cabinet", "Bicycle_helmet",
                           "Table_tennis_racket", "Bathroom_accessory", "Stationary_bicycle", "Torch",
                           "Closet", "Couch"]:
            min_hypernym_path.append(f"{synset_name}.n.01")
            category_to_synset[cat['name']] = f"{synset_name}.n.01"

        edges = add_all_edges_of_one_hypernym(min_hypernym_path, edges)

        # add transitive edges for instances
        if cat['name'] in instances_hierarchy:
            for instance in instances_hierarchy[cat['name']]:
                edges = add_all_edges_of_one_hypernym(min_hypernym_path + [instance], edges)

        # print(frequent_synset.hypernym_paths())
    # save_json(list(edges), "./json_files/all_edges.json")

    nodes = {}
    root = next(iter(set(start for start, _ in edges) - set(end for _, end in edges)))
    for start, end in edges:
        nodes.setdefault(start, {})[end] = nodes.setdefault(end, {})

    tree = {root: nodes[root]}
    save_json(tree, path)

    # save_json(category_to_synset, "./json_files/category_to_synset.json")
    # synset_to_category = {}
    # for k, v in category_to_synset.items():
    #     if v in synset_to_category:
    #         print("what??")
    #     else:
    #         synset_to_category[v] = k

    # todo: synset_to_category has 275 keys instead of 277 because of glove and torch
    synset_to_category = {v: k for k, v in category_to_synset.items()}
    synset_to_category['baseball_glove.n.01'] = 'Baseball glove'
    # Glove and glove do not have any instances
    # the corresponding synset for glove, Glove and Baseball glove are all 'baseball_glove.n.01'

    # save_json(synset_to_category, "./json_files/synset_to_category.json")

    contract(tree, synset_to_category)

    # remove categories that do not have any instances in the dataset (only 186 categories have instances out of 277)
    synset_to_category_to_be_deleted = {k: v for k, v in synset_to_category.items() if v not in instances_hierarchy}

    for synset in synset_to_category_to_be_deleted.keys():
        if not delete_leaf(tree, node=synset):
            print(f"synset {synset} not deleted!")
        contract(tree, synset_to_category)
    save_json(tree, path)

    return tree


def delete_leaf(tree, node):
    to_check = list(tree.keys())
    while to_check:
        for id in to_check:
            subtree = tree[id]
            if id == node and len(subtree) == 0:
                tree.pop(id)
                return True
        to_check = []
    for subtree in tree.values():
        deleted = delete_leaf(subtree, node)
        if deleted:
            return True


def contract(tree, synset_to_category):
    to_check = list(tree.keys())
    next_to_check = []
    while to_check:
        for id in to_check:
            subtree = tree[id]
            # do not delete main categories with only one instance
            if id in synset_to_category:
                continue
            if len(subtree) == 1:
                # remove the child
                del (tree[id])
                subsubid = list(subtree.keys())[0]
                subsubval = list(subtree.values())[0]
                tree[subsubid] = subsubval
                next_to_check.append(subsubid)
        to_check = next_to_check
        next_to_check = []
    for subtree in tree.values():
        contract(subtree, synset_to_category)


def bfs(tree, levels, current_level):
    levels[current_level].extend(list(tree.keys()))
    for subtree in tree.values():
        bfs(subtree, levels, current_level+1)


def path_to_leaves(root, tree, path, pathLen, all_paths):
    if (len(path) > pathLen):
        path[pathLen] = root
        pathLen += 1

    elif root != "start":
        path.append(root)
        pathLen += 1

    if not tree.values():
        all_paths.append(path[0: pathLen])
        for i in path[0: pathLen]:
            print(i, " ", end="")
        print()
    else:
        for subid, subtree in tree.items():
            # print(path)
            path_to_leaves(subid, subtree, path, pathLen, all_paths)


def transitive_closure(all_paths, save_loc="noun_closure"):

    # make sure each edge is included only once
    edges = set()
    for path in all_paths:
        path.reverse()
        for child in range(len(path)):
            for parent in range(child + 1, len(path)):
                edges.add((path[child], path[parent]))

    nouns = pandas.DataFrame(list(edges), columns=['id1', 'id2'])
    nouns['weight'] = 1

    nouns.to_csv(f'./{save_loc}.csv', index=False)
    return nouns


def get_instance_hierarchies(train_set):
    instance_hierarchy = {}
    for img in train_set['images']:
        if img['main_category'] in instance_hierarchy:
            instance_hierarchy[img['main_category']].add(img['group_id'])
        else:
            instance_hierarchy[img['main_category']] = {img['group_id']}
    a = dict(sorted(instance_hierarchy.items()))
    # save_json({k: list(v) for k, v in a.items()}, "./json_files/instances_hierarchy.json")
    return {k: list(v) for k, v in a.items()}


if __name__ == "__main__":
    train = load_json("../../../project/XXXX-6/dataset/train_.json")

    instances_hierarchy = get_instance_hierarchies(train)  # 186 main categories
    # instances_hierarchy = load_json("./json_files/instances_hierarchy.json")

    # tree = {1: {2: {3: {}, 4: {}}, 5: {6: {}, 7: {}, 8: {}}, 9: {10: {11: {12: {13: {}, 14: {}}}}}}}
    # contract(tree, dict())
    # delete_leaf(tree, node=4)
    # contract(tree, dict())

    tree = build_hierarchy(instances_hierarchy, "./json_files/contracted_hierarchy_with_instances.json")

    levels = {1: [], 2: [], 3: [], 4: [], 5: [], 6: [], 7: [], 8: [], 9: [], 10: [], 11: [], 12: [], 13: [], 14: []}
    bfs(tree, levels, 1)
    save_json(levels, "./json_files/levels.json")

    path, all_paths = [], []
    path_to_leaves("start", tree, path, 0, all_paths)
    nouns = transitive_closure(all_paths, "186_categories_closure")

    # sorted_ind = creat_histogram("../../../project/XXXX-6/dataset/train_.json", "histogram_train")
    # creat_histogram("./test_.json", "histogram_test", sorted_ind)
    # creat_histogram("../../../project/XXXX-6/dataset/validation_.json", "histogram_val", sorted_ind)
