################################################################################
# Copyright (c) 2022 ContinualAI.                                              #
# Copyrights licensed under the MIT License.                                   #
# See the accompanying LICENSE file for terms.                                 #
#                                                                              #
# Date: 03-02-2022                                                             #
# Author(s): Lorenzo Pellegrini                                                #
# E-mail: contact@continualai.org                                              #
# Website: avalanche.continualai.org                                           #
################################################################################

"""
Starting template for the "object classification - instances" track

Mostly based on Avalanche's "getting_started.py" example.

The template is organized as follows:
- The template is split in sections (CONFIG, TRANSFORMATIONS, ...) that can be
    freely modified.
- Don't remove the mandatory plugin (in charge of storing the test output).
- You will write most of the logic as a Strategy or as a Plugin. By default,
    the Naive (plain fine tuning) strategy is used.
- The train/eval loop should be left as it is.
- The Naive strategy already has a default logger + the accuracy metric. You
    are free to add more metrics or change the logger.
- The use of Avalanche training and logging code is not mandatory. However,
    you are required to use the given benchmark generation procedure. If not
    using Avalanche, make sure you are following the same train/eval loop and
    please make sure you are able to export the output in the expected format.
"""
import argparse
import datetime
import itertools
import time
from os.path import expanduser
from pathlib import Path
from typing import List
from typing import Sequence

import networkx as nx
import numpy as np
import random
import torch
from pytorchcv.model_provider import get_model as ptcv_get_model
from torch.nn import CrossEntropyLoss, Linear
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR
from torchvision import transforms
from torchvision.transforms import ToTensor, RandomCrop, Compose

from avalanche.benchmarks.datasets import CIFAR100, CIFAR10
# from avalanche.benchmarks.generators.benchmark_generators import nc_benchmark
from avalanche.benchmarks import nc_benchmark
from avalanche.benchmarks.utils import AvalancheDataset
# from avalanche.benchmarks.utils.adaptive_transform import Compose
from avalanche.core import SupervisedPlugin
from avalanche.evaluation.metrics import accuracy_metrics, loss_metrics, forward_transfer_metrics, bwt_metrics, \
    timing_metrics, forgetting_metrics, cpu_usage_metrics, confusion_matrix_metrics, disk_usage_metrics
from avalanche.logging import InteractiveLogger, TensorboardLogger, TextLogger  # , WandBLogger
from avalanche.models import IcarlNet, make_icarl_net, initialize_icarl_net
from avalanche.models.dynamic_optimizers import add_new_params_to_optimizer
from avalanche.training.determinism.rng_manager import RNGManager
from avalanche.training.plugins import EvaluationPlugin
# from avalanche.training.plugins.checkpoint import CheckpointPlugin, FileSystemCheckpointStorage
from avalanche.training.plugins.lr_scheduling import LRSchedulerPlugin
from avalanche.training.supervised.icarl import ICaRL
from avalanche.training.supervised.der import DER
from avalanche.training.supervised.l2p import LearningToPrompt
from avalanche.training.supervised.strategy_wrappers import Naive, GDumb, EWC
from data_analysis_networkx import parent_child as cifar100_parent_child
from devkit_tools.benchmarks import challenge_classification_benchmark, demo_classification_benchmark
from devkit_tools.challenge_constants import DEFAULT_CHALLENGE_CLASS_ORDER_SEED
from devkit_tools.metrics.classification_output_exporter import \
    ClassificationOutputExporter
from devkit_tools.utils import load_json, count_parameters
from utils import icarl_cifar100_augment_data, get_dataset_per_pixel_mean
from hyperbolic_icarl import HyperICaRL
import geoopt
from torch.nn import Module
from devkit_tools.utils import load_json, unpickle
from hierarchical_metrics import hierarchical_accuracy_metrics, mistaken_class_confusion_matrix_metrics
import os.path
import sys
import time
from copy import copy
import dill
from avalanche.checkpointing.checkpoint import maybe_load_checkpoint, save_checkpoint


# TODO: change this to the path where you downloaded (and extracted) the dataset
# DATASET_PATH = Path.home() / 'clvision-challenge-2022' / 'dataset'
# DATASET_PATH = Path('/scratch-shared/XXXX-6/dataset')
# DATASET_PATH = Path("/project/XXXX-6/dataset")
DATASET_PATH = Path.home() / 'dataset'


# TODO: implement checkmarks https://github.com/ContinualAI/avalanche/blob/master/examples/checkpointing.py


def reproduce(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False
    # todo: torch.backends.cudnn.benchmark = False
    # Disabling this feature with torch.backends.cudnn.benchmark = False causes cuDNN to deterministically
    # select an algorithm, possibly at the cost of reduced performance


# def maybe_load_checkpoint(strategy, fname, map_location=None):
#     if not os.path.exists(fname):
#         return None, 0
#
#     ckp = torch.load(fname, pickle_module=dill, map_location=map_location)
#
#     print(ckp)
#     strategy.__dict__.update(ckp['strategy'].__dict__)
#     exp_counter = ckp['exp_counter']
#     return strategy, exp_counter


# def save_checkpoint(strategy, fname, exclude=None):
#     if exclude is None:
#         exclude = []
#     ended_experience_counter = strategy.clock.train_exp_counter
#
#     strategy = copy(strategy)
#     for attr in exclude:
#         delattr(strategy, attr)
#
#     checkpoint_data = {
#         'strategy': strategy,
#         'rng_manager': RNGManager,
#         'exp_counter': ended_experience_counter
#     }
#
#     print('Saving checkpoint...')
#     start_time = time.time()
#     try:
#         torch.save(checkpoint_data, fname, pickle_module=dill)
#     except Exception as e:
#         print('Error saving checkpoint')
#         print(e)
#         the_type, the_value, the_traceback = sys.exc_info()
#         print(the_type)
#         print(the_value)
#         print(the_traceback)
#     else:
#         end_time = time.time()
#         print('Checkpoint duration:', end_time - start_time)
#         print('Checkpoint', ended_experience_counter, 'saved!')


def check_gradients(model):
    for name, param in model.named_parameters():
        print(name, param.requires_grad)


class CIFAR100BufferAugmentation(object):
    def __init__(self, pretrained=False):
        self.pretrained = pretrained

    def __call__(self, img):
        # Apply your custom augmentation logic using self.input_value
        img = img.numpy()
        padded = np.pad(img, ((0, 0), (4, 4), (4, 4)), mode="constant")
        random_cropped = np.zeros(img.shape, dtype=np.float32)
        crop = np.random.randint(0, high=8 + 1, size=(2,))

        if self.pretrained:
            image_size = 224
        else:
            image_size = 32

        # Cropping and possible flipping
        if np.random.randint(2) > 0:
            random_cropped[:, :, :] = padded[
                                      :, crop[0]: (crop[0] + image_size), crop[1]: (crop[1] + image_size)
                                      ]
        else:
            random_cropped[:, :, :] = padded[
                                      :, crop[0]: (crop[0] + image_size), crop[1]: (crop[1] + image_size)
                                      ][:, :, ::-1]

        t = torch.tensor(random_cropped)
        return t


def icarl_egoobjects_augment_data(img):
    img = img.numpy()
    padded = np.pad(img, ((0, 0), (4, 4), (4, 4)), mode="constant")  # no padding in rgb, just in width and height
    random_cropped = np.zeros(img.shape, dtype=np.float32)
    crop = np.random.randint(0, high=8 + 1, size=(2,))

    # Cropping and possible flipping
    if np.random.randint(2) > 0:
        random_cropped[:, :, :] = padded[:, crop[0]: (crop[0] + 224), crop[1]: (crop[1] + 224)]
    else:
        random_cropped[:, :, :] = padded[:, crop[0]: (crop[0] + 224), crop[1]: (crop[1] + 224)][:, :, ::-1]
    t = torch.tensor(random_cropped)
    return t


def main(args):
    reproduce(args.seed)
    RNGManager.set_random_seeds(args.seed)
    device = torch.device(
        f"cuda:{args.cuda}"
        if args.cuda >= 0 and torch.cuda.is_available()
        else "cpu"
    )
    path = Path(f'../output/clvision-challenge-2022/baseline/{args.EXP_NAME}/')
    path_ckpt = Path(f'../output/clvision-challenge-2022/checkpoints/{args.EXP_NAME}/')
    path_tensors = Path(f'../output/clvision-challenge-2022/checkpoints/{args.EXP_NAME}/tensors/')
    path.mkdir(parents=True, exist_ok=True)
    path_ckpt.mkdir(parents=True, exist_ok=True)
    path_tensors.mkdir(parents=True, exist_ok=True)

    if args.benchmark == "egoobjects_demo":
        parent_child = load_json("./json_files/all_edges.json")
        hierarchy = nx.DiGraph(parent_child)
        torchvision_normalization = transforms.Normalize(  # todo get_dataset_per_pixel_mean
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225])

        # Add additional transformations here
        train_transform = Compose(
            [RandomCrop(224, padding=10, pad_if_needed=True),
             ToTensor(),
             torchvision_normalization]
        )

        # Don't add augmentation transforms to the eval transformations!
        eval_transform = Compose([ToTensor(), torchvision_normalization])

        benchmark = demo_classification_benchmark(
            dataset_path=DATASET_PATH,
            class_order_seed=DEFAULT_CHALLENGE_CLASS_ORDER_SEED,
            train_transform=train_transform,
            eval_transform=eval_transform
        )
    elif args.benchmark == "egoobjects_challenge":
        parent_child = load_json("./json_files/all_edges.json")
        hierarchy = nx.DiGraph(parent_child)
        torchvision_normalization = transforms.Normalize(  # todo get_dataset_per_pixel_mean
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225])

        # Add additional transformations here
        train_transform = Compose(
            [RandomCrop(224, padding=10, pad_if_needed=True),
             ToTensor(),
             torchvision_normalization]
        )

        # Don't add augmentation transforms to the eval transformations!
        eval_transform = Compose([ToTensor(), torchvision_normalization])

        benchmark = challenge_classification_benchmark(
            dataset_path=DATASET_PATH,
            class_order_seed=DEFAULT_CHALLENGE_CLASS_ORDER_SEED,
            train_transform=train_transform,
            eval_transform=eval_transform,
            n_exps=args.n_experiences,
            # n_validation_videos=1,
            unlabeled_test_set=False,
        )
    elif args.benchmark == "cifar10":
        hierarchy = None
        per_pixel_mean = get_dataset_per_pixel_mean(
            CIFAR10(
                expanduser("~") + "/.avalanche/data/cifar10/",
                train=True,
                download=True,
                transform=transforms.Compose([transforms.ToTensor()]),))

        transforms_group = dict(
            eval=(
                transforms.Compose(
                    [
                        transforms.ToTensor(),
                        lambda img_pattern: img_pattern - per_pixel_mean,
                    ]
                ),
                None,
            ),
            train=(
                transforms.Compose(
                    [
                        transforms.ToTensor(),
                        lambda img_pattern: img_pattern - per_pixel_mean,
                        icarl_cifar100_augment_data,
                    ]
                ),
                None,
            ),
        )

        train_set = CIFAR10(
            expanduser("~") + "/.avalanche/data/cifar10/",
            train=True,
            download=True,
        )
        test_set = CIFAR10(
            expanduser("~") + "/.avalanche/data/cifar10/",
            train=False,
            download=True,
        )

        train_set = AvalancheDataset(
            train_set,
            transform_groups=transforms_group,
            initial_transform_group="train",
        )
        test_set = AvalancheDataset(
            test_set,
            transform_groups=transforms_group,
            initial_transform_group="eval",
        )

        benchmark = nc_benchmark(
            train_dataset=train_set,
            test_dataset=test_set,
            n_experiences=args.n_experiences,
            task_labels=False,
            seed=args.seed,
            shuffle=True,  # todo
            fixed_class_order=args.fixed_class_order,
        )
    elif args.benchmark == "cifar100":
        hierarchy = nx.DiGraph(cifar100_parent_child)
        # per_pixel_mean = get_dataset_per_pixel_mean(
        #     CIFAR100(
        #         expanduser("~") + "/.avalanche/data/cifar100/",
        #         train=True,
        #         download=True,
        #         transform=transforms.Compose([transforms.ToTensor()]),
        #     )
        # )
        #
        # transforms_group = dict(
        #     eval=(
        #         transforms.Compose(
        #             [
        #                 transforms.ToTensor(),
        #                 lambda img_pattern: img_pattern - per_pixel_mean,
        #             ]
        #         ),
        #         None,
        #     ),
        #     train=(
        #         transforms.Compose(
        #             [
        #                 transforms.ToTensor(),
        #                 lambda img_pattern: img_pattern - per_pixel_mean,
        #                 icarl_cifar100_augment_data,
        #             ]
        #         ),
        #         None,
        #     ),
        # )
        cmean = (0.5070751592371323, 0.48654887331495095, 0.4409178433670343)
        cstd = (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)

        # Transforms.
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(cmean, cstd)
        ])

        if args.enable_pretraining:
            transform_train.transforms.insert(0, transforms.RandomCrop(224, padding=4)),
            transform_train.transforms.insert(0, transforms.Resize((224, 224)))
        else:
            transform_train.transforms.insert(0, transforms.RandomCrop(32, padding=4)),

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cmean, cstd)
        ])

        if args.enable_pretraining:
            transform_test.transforms.insert(0, transforms.Resize((224, 224)))

        transforms_group = dict(
            eval=(transform_test, None,),
            train=(transform_train, None,),
        )
        train_set = CIFAR100(
            expanduser("~") + "/.avalanche/data/cifar100/",
            train=True,
            download=True,
        )
        test_set = CIFAR100(
            expanduser("~") + "/.avalanche/data/cifar100/",
            train=False,
            download=True,
        )

        train_set = AvalancheDataset(
            train_set,
            transform_groups=transforms_group,
            initial_transform_group="train",
        )
        test_set = AvalancheDataset(
            test_set,
            transform_groups=transforms_group,
            initial_transform_group="eval",
        )

        benchmark = nc_benchmark(
            train_dataset=train_set,
            test_dataset=test_set,
            n_experiences=args.n_experiences,
            task_labels=False,
            seed=args.seed,
            shuffle=False, #todo
            fixed_class_order=[
                87,
                0,
                52,
                58,
                44,
                91,
                68,
                97,
                51,
                15,
                94,
                92,
                10,
                72,
                49,
                78,
                61,
                14,
                8,
                86,
                84,
                96,
                18,
                24,
                32,
                45,
                88,
                11,
                4,
                67,
                69,
                66,
                77,
                47,
                79,
                93,
                29,
                50,
                57,
                83,
                17,
                81,
                41,
                12,
                37,
                59,
                25,
                20,
                80,
                73,
                1,
                28,
                6,
                46,
                62,
                82,
                53,
                9,
                31,
                75,
                38,
                63,
                33,
                74,
                27,
                22,
                36,
                3,
                16,
                21,
                60,
                19,
                70,
                90,
                89,
                43,
                5,
                42,
                65,
                76,
                40,
                30,
                23,
                85,
                2,
                95,
                56,
                48,
                71,
                64,
                98,
                13,
                99,
                7,
                34,
                55,
                54,
                26,
                35,
                39,],
        )

    plugins: List[SupervisedPlugin] = [
        # checkpoint_plugin,
        ClassificationOutputExporter(
            benchmark=benchmark,
            save_folder=f'../output/clvision-challenge-2022/baseline/{args.EXP_NAME}/instance_classification_results')
    ]

    evaluator = EvaluationPlugin(
        accuracy_metrics(minibatch=True, epoch=True, experience=True, stream=True),
        hierarchical_accuracy_metrics(minibatch=True, epoch=True, experience=True, stream=True,
                                      accuracy_type="sibling"),
        hierarchical_accuracy_metrics(minibatch=True, epoch=True, experience=True, stream=True, accuracy_type="cousin"),
        hierarchical_accuracy_metrics(minibatch=True, epoch=True, experience=True, stream=True,
                                      accuracy_type="lca_distance"),
        # mistaken_class_confusion_matrix_metrics(num_classes=benchmark.n_classes, save_image=True, stream=True, level=args.level),
        loss_metrics(minibatch=True, epoch=True, experience=True, stream=True),
        timing_metrics(epoch=True, epoch_running=True, experience=True, stream=True),
        forgetting_metrics(experience=True, stream=True),
        cpu_usage_metrics(experience=True),
        confusion_matrix_metrics(num_classes=benchmark.n_classes, save_image=True, stream=True),
        disk_usage_metrics(minibatch=True, epoch=True, experience=True, stream=True),
        # forward_transfer_metrics(experience=True, stream=True),
        bwt_metrics(experience=True, stream=True),
        # collect_all=True,
        loggers=[InteractiveLogger(),
                 TextLogger(open(f'../output/clvision-challenge-2022/baseline/{args.EXP_NAME}/log.txt', 'a')),
                 TensorboardLogger(
                     tb_log_dir=f'../output/clvision-challenge-2022/baseline/{args.EXP_NAME}/exp_' + datetime.datetime.now().isoformat()),
                 # WandBLogger(project_name=args.EXP_NAME, config=vars(args),
                 #             dir=f'./output/baseline/{args.EXP_NAME}/wandb_'+datetime.datetime.now().isoformat())
                 ],
        # benchmark=benchmark,
    )

    if args.baseline == "icarl":

        if args.benchmark.startswith("cifar"):
            augmentation = CIFAR100BufferAugmentation(args.enable_pretraining)
        elif args.benchmark.startswith("egoobjects"):
            augmentation = icarl_egoobjects_augment_data

        # model: IcarlNet = make_icarl_net(num_classes=benchmark.n_classes)

        if args.enable_pretraining:
            # from torchvision.models import get_model, list_models
            # entrypoints = torch.hub.list('pytorch/vision:v0.13.1', force_reload=True)
            if args.pretrained_model == "ResNet34_Weights.IMAGENET1K_V1":
                model = torch.hub.load("pytorch/vision:v0.13.1", "resnet34", weights=args.pretrained_model)
                model.fc = torch.nn.Identity()
                classifier = torch.nn.Linear(512, benchmark.n_classes)
                classifier.apply(initialize_icarl_net)
            elif args.pretrained_model == "Wide_ResNet50_2_Weights.IMAGENET1K_V2":
                model = torch.hub.load("pytorch/vision:v0.13.1", "wide_resnet50_2", weights=args.pretrained_model)
                model.fc = torch.nn.Identity()
                classifier = torch.nn.Linear(2048, benchmark.n_classes)
                classifier.apply(initialize_icarl_net)
            elif args.pretrained_model == "RegNet_X_16GF_Weights.IMAGENET1K_V2":
                model = torch.hub.load("pytorch/vision:v0.13.1", "regnet_x_16gf", weights=args.pretrained_model)
                model.fc = torch.nn.Identity()
                classifier = torch.nn.Linear(2048, benchmark.n_classes)
                classifier.apply(initialize_icarl_net)

        else:
            from resnet import resnet34
            model = resnet34(dims=benchmark.n_classes, with_classfier=False)
            model.apply(initialize_icarl_net)
            classifier = model.fc

        if args.fixed_backbone:
            for param in model.parameters():
                param.requires_grad = False
            for param in classifier.parameters():
                param.requires_grad = True
            if args.n_trainable_layers > 0:
                module_names = [name for name, module in model.named_modules() if len(list(module.parameters())) > 0]
                for name, param in model.named_parameters():
                    if name.startswith(tuple(module_names[len(module_names) - args.n_trainable_layers:])):
                        param.requires_grad = True

            optim = SGD([
                {'params': filter(lambda p: p.requires_grad==True, itertools.chain(model.parameters(), classifier.parameters()))},
                # {'params': classifier.parameters()} -> dynamic optimizer does not accept > 2 param groups
            ],
                lr=args.lr,
                weight_decay=0.00001,
                momentum=0.9,
            )
        else:
            for param in model.parameters():
                param.requires_grad = True
            for param in classifier.parameters():
                param.requires_grad = True
            optim = SGD([
                {'params': itertools.chain(model.parameters(), classifier.parameters())},
                # {'params': classifier.parameters()} -> dynamic optimizer does not accept > 2 param groups
            ],
                lr=args.lr,
                weight_decay=0.00001,
                momentum=0.9,
            )
        check_gradients(model)
        check_gradients(classifier)
        print(f"#trainable params of the backbone: {count_parameters(model)} #trainable params of the classifier: {count_parameters(classifier)}")
        if args.lr_scheduler == "multisteplr":
            if args.train_epochs == 70:
                sched = LRSchedulerPlugin(
                    MultiStepLR(optim, [49, 63], gamma=1.0 / 5.0)
                )
            else:
                sched = LRSchedulerPlugin(
                    MultiStepLR(optim, [50, 100, 150], gamma=1.0 / 5.0)
                )
        elif args.lr_scheduler == "cosineannealinglr":
            sched = LRSchedulerPlugin(
                CosineAnnealingLR(optim, T_max=args.train_epochs)
            )

        cl_strategy = ICaRL(
            model,
            classifier,
            optim,
            memory_size=args.memory_size, #2000,
            buffer_transform=transforms.Compose([augmentation]), #transform applied on buffer elements already modified by test_transform
            device=device,
            train_mb_size=args.batch_size,
            fixed_memory=True,
            train_epochs=args.train_epochs,
            #todo: eval_mb_size?
            plugins=plugins + [sched],
            evaluator=evaluator,
            # eval_every=0,
        )
        # if args.val:
        #     cl_strategy, initial_exp = maybe_load_checkpoint(
        #         cl_strategy,
        #         f'../output/clvision-challenge-2022/checkpoints/{args.EXP_NAME}/checkpoint.pkl',
        #         map_location=device)
        #     model.eval()
        #     cl_strategy.eval(benchmark.test_stream)

    elif args.baseline == "hypericarl":

        if args.benchmark.startswith("cifar"):
            augmentation = CIFAR100BufferAugmentation(args.enable_pretraining)
        elif args.benchmark.startswith("egoobjects"):
            augmentation = icarl_egoobjects_augment_data

        class HyperClassifier(Module):
            def __init__(self):
                super().__init__()
                if args.prototypes == "hyperbolic":
                    # if args.benchmark.startswith("egoobjects"):
                    #     chkpnt = torch.load('./embeddings/poincare/dim64/nouns.bin.best')
                    #     prototype_labels = chkpnt['objects']
                    #     prototype_embeddings = chkpnt['embeddings'].to(device)
                    #     instance_id_to_class_label = load_json("./json_files/instance_id_to_class_label.json")
                    #     class_label_to_instance_id = {lbl: inst for inst, lbl in instance_id_to_class_label.items()}
                    #
                    #     indices_prototypes = torch.zeros(1110)
                    #     for class_lbl in range(1110):
                    #         indices_prototypes[class_lbl] = prototype_labels.index(class_label_to_instance_id[class_lbl])
                    #     # print(self.prototype_embeddings[indices_prototypes.long()].shape) -> torch.Size([1110, 5])
                    # else:
                    #     chkpnt = unpickle(f'./embeddings/entailment/cifar100_checkpoint_dim64_9000epochs_c1')
                    #     prototype_labels = chkpnt['objects']
                    #     prototype_embeddings = torch.from_numpy(chkpnt['embeddings']).to(device)
                    #     indices_prototypes = torch.zeros(100)
                    #     for class_lbl in range(100):
                    #         indices_prototypes[class_lbl] = prototype_labels.index(str(class_lbl))
                    # self.all_prototypes = prototype_embeddings[indices_prototypes.long()]
                    self.all_prototypes = torch.load(f"{args.embedding_dir}").to(device)
                    for prototype in self.all_prototypes:
                        prototype *= 1 / (np.sqrt(args.c))
                elif args.prototypes == "hyperspherical":
                    self.all_prototypes = torch.from_numpy(np.load(f"{args.embedding_dir}")).float().to(device)
                    self.all_prototypes *= args.scale_factor
                self.temperature = args.temperature
                self.manifold = geoopt.PoincareBallExact(c=args.c)

            def forward(self, exp_mapped_feature):
                hype_logits = -self.manifold.dist(exp_mapped_feature[:, None, :], self.all_prototypes) / self.temperature
                return hype_logits

        # model = make_icarl_net(num_classes=benchmark.n_classes)
        if args.enable_pretraining:
            if args.pretrained_model == "ResNet34_Weights.IMAGENET1K_V1":
                model = torch.hub.load("pytorch/vision:v0.13.1", "resnet34", weights=args.pretrained_model)
                model.fc = torch.nn.Linear(512, args.emb_size)
            elif args.pretrained_model == "Wide_ResNet50_2_Weights.IMAGENET1K_V2":
                model = torch.hub.load("pytorch/vision:v0.13.1", "wide_resnet50_2", weights=args.pretrained_model)
                model.fc = torch.nn.Linear(2048, args.emb_size)
            elif args.pretrained_model == "RegNet_X_16GF_Weights.IMAGENET1K_V2":
                model = torch.hub.load("pytorch/vision:v0.13.1", "regnet_x_16gf", weights=args.pretrained_model)
                model.fc = torch.nn.Linear(2048, args.emb_size)

        else:
            from resnet import resnet34
            model = resnet34(dims=args.emb_size, with_classfier=True)

        # if args.prototypes == "hyperspherical": # --emb_size should be (#classes - 1)
        # baseline and our model should have the same number of parameters, so we need an extra linear layer
        # it's still not the same cause the liear layer is 64 -> 64 but in baseline is 64 -> 100
        # model.feature_extractor = torch.nn.Sequential(model.feature_extractor, torch.nn.Linear(64, out_features=args.emb_size))
        # model.apply(initialize_icarl_net)
        if args.fixed_backbone:
            for param in model.parameters():
                param.requires_grad = False

            module_names = [name for name, module in model.named_modules() if len(list(module.parameters())) > 0]
            for name, param in model.named_parameters():
                if name.startswith(tuple(module_names[len(module_names) - (args.n_trainable_layers+1):])):
                    param.requires_grad = True

            optim = SGD([
                {'params': filter(lambda p: p.requires_grad==True, itertools.chain(model.parameters()))},
            ],
                lr=args.lr,
                weight_decay=0.00001,
                momentum=0.9,
            )
        else:
            for param in model.parameters():
                param.requires_grad = True
            for param in model.fc.parameters():
                param.requires_grad = True
            optim = SGD([
                {'params': model.parameters()},
                # {'params': classifier.parameters()} -> dynamic optimizer does not accept > 2 param groups
            ],
                lr=args.lr,
                weight_decay=0.00001,
                momentum=0.9,
            )
        check_gradients(model)
        print(f"#trainable params of the backbone: {count_parameters(model)} #trainable params of the classifier: {count_parameters(model.fc)}")
        if args.lr_scheduler == "multisteplr":
            if args.train_epochs == 70:
                sched = LRSchedulerPlugin(
                    MultiStepLR(optim, [49, 63], gamma=1.0 / 5.0)
                )
            else:
                sched = LRSchedulerPlugin(
                    MultiStepLR(optim, [50, 100, 150], gamma=1.0 / 5.0)
                )
        elif args.lr_scheduler == "cosineannealinglr":
            sched = LRSchedulerPlugin(
                CosineAnnealingLR(optim, T_max=args.train_epochs)
            )

        cl_strategy = HyperICaRL(
            args,
            model,
            HyperClassifier(),
            optim,
            memory_size=args.memory_size, #2000,
            buffer_transform=transforms.Compose([augmentation]), #transform applied on buffer elements already modified by test_transform
            device=device,
            train_mb_size=args.batch_size,
            fixed_memory=True,
            train_epochs=args.train_epochs,
            plugins=plugins + [sched],
            evaluator=evaluator,
            # eval_every=0,
        )
        # if args.val:
        #     cl_strategy, initial_exp = maybe_load_checkpoint(
        #         cl_strategy,
        #         f'../output/clvision-challenge-2022/checkpoints/{args.EXP_NAME}/checkpoint.pkl',
        #         map_location=device)
        #     model.eval()

    elif args.baseline == "der":
        if args.enable_pretraining:
            if args.pretrained_model == "ResNet34_Weights.IMAGENET1K_V1":
                model = torch.hub.load("pytorch/vision:v0.13.1", "resnet34", weights=args.pretrained_model)
                model.fc = Linear(in_features=512, out_features=benchmark.n_classes, bias=True)
            elif args.pretrained_model == "Wide_ResNet50_2_Weights.IMAGENET1K_V2":
                model = torch.hub.load("pytorch/vision:v0.13.1", "wide_resnet50_2", weights=args.pretrained_model)
                model.fc = Linear(in_features=2048, out_features=benchmark.n_classes, bias=True)
            elif args.pretrained_model == "RegNet_X_16GF_Weights.IMAGENET1K_V2":
                model = torch.hub.load("pytorch/vision:v0.13.1", "regnet_x_16gf", weights=args.pretrained_model)
                model.fc = Linear(in_features=2048, out_features=benchmark.n_classes, bias=True)
        else:
            from resnet import resnet34
            model = resnet34(dims=benchmark.n_classes, with_classfier=True)

        if args.fixed_backbone:
            for param in model.parameters():
                param.requires_grad = False
            for param in model.fc.parameters():
                param.requires_grad = True
            if args.n_trainable_layers > 0:
                module_names = [name for name, module in model.named_modules() if len(list(module.parameters())) > 0]
                for name, param in model.named_parameters():
                    if name.startswith(tuple(module_names[len(module_names) - args.n_trainable_layers:])):
                        param.requires_grad = True
            optim = SGD([
                {'params': filter(lambda p: p.requires_grad == True, model.parameters())},
                # {'params': classifier.parameters()} -> dynamic optimizer does not accept > 2 param groups
            ],
                lr=args.lr,
                weight_decay=0.00001,
                momentum=0.9,
            )
        else:
            for param in model.parameters():
                param.requires_grad = True
            optim = SGD([
                {'params': model.parameters()},
                # {'params': classifier.parameters()} -> dynamic optimizer does not accept > 2 param groups
            ],
                lr=args.lr,
                weight_decay=0.00001,
                momentum=0.9,
            )
        if args.lr_scheduler == "multisteplr":
            if args.train_epochs == 70:
                sched = LRSchedulerPlugin(
                    MultiStepLR(optim, [49, 63], gamma=1.0 / 5.0)
                )
            else:
                sched = LRSchedulerPlugin(
                    MultiStepLR(optim, [50, 100, 150], gamma=1.0 / 5.0)
                )
        elif args.lr_scheduler == "cosineannealinglr":
            sched = LRSchedulerPlugin(
                CosineAnnealingLR(optim, T_max=args.train_epochs)
            )

        cl_strategy = DER(
            model=model,
            optimizer=optim,
            mem_size=args.memory_size,
            # batch_size_mem=10,
            train_mb_size=args.batch_size,
            device=device,
            eval_mb_size=100,
            train_epochs=args.train_epochs,
            plugins=plugins + [sched],
            evaluator=evaluator,
        )

    if args.val:
        # print(cl_strategy.train_mb_size, cl_strategy.eval_mb_size, cl_strategy.evaluator.metrics)
        cl_strategy, initial_exp = maybe_load_checkpoint(
            cl_strategy,
            f'../output/clvision-challenge-2022/checkpoints/{args.EXP_NAME}/checkpoint.pkl',
            map_location=device)
        model.eval()
        # print(cl_strategy.train_mb_size, cl_strategy.eval_mb_size, cl_strategy.evaluator.metrics)
        #todo check batch size and other args that we set before loading checkpoint
        # maybe the checkpoint doesn't have the hierarchical confusion matrix!! evaluator.plugin

        #todo: delattr(cl_strategy, "evaluator"), cl_strategy.evaluator = evaluator
        # TRAINING LOOP
        results = []
        start_time = time.time()
        print("Computing accuracy on the complete test set")
        results.append(cl_strategy.eval(benchmark.test_stream))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cuda",
        type=int,
        default=0,
        help="Select zero-indexed cuda device. -1 to use CPU.",
    )
    parser.add_argument(
        "--EXP_NAME",
        type=str,
        default="cope_ego",
        help="The name of the experiment.",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="egoobjects_challenge",
        help="defines the benchmark: cifar10, cifar100, egoobjects_challenge, egoobjects_demo",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default="cope",
        help="The name of the baseline.",
    )
    parser.add_argument(
        "--distil_type",
        type=str,
        default="sigmoid",
        help="The name of the distillation method. Could be: sigmoid, mse, softmax_crossentropy and softmax_KL",
    )
    parser.add_argument(
        "--distil_type_ce",
        type=str,
        default="ce1",
        help="The name of the distillation method. Could be: ce1 or ce2",
    )
    parser.add_argument(
        "--evaluation",
        type=str,
        default="NCM",
        help="The name of the evaluation methods. Could be: NCM or NHP or ",
    )
    parser.add_argument(
        "--lamb",
        type=float,
        default=1,
        help="The lambda hyperparameter that multiplies with distillation loss.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=100,
        help="The batch size for training.",
    )
    parser.add_argument(
        "--train_epochs",
        type=int,
        default=100,
        help="The number of training epochs.",
    )
    parser.add_argument(
        '--val',
        action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_CHALLENGE_CLASS_ORDER_SEED,
        help="The number of training epochs.",
    )
    parser.add_argument(
        '--fixed_class_order',
        type=Sequence[int],
        default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        help="If not None, the class order to use (overrides the shuffle argument)."
    )
    parser.add_argument(
        "--c",
        type=float,
        default=1,
        help="The curvature of poincare model. Can be any value > 0 ",
    )
    parser.add_argument(
        "--r",
        type=float,
        default=1.5,
        help="The clipping hyper parameter.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="The temperature hyperparemeter for calculating hyperbolic distances.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2.0,
        help="The learning rate",
    )
    parser.add_argument(
        "--n_experiences",
        type=int,
        default=10,
        help="The number of experiences.",
    )
    parser.add_argument(
        "--emb_size",
        type=int,
        default=64,
        help="The size of feature coming out of Linear layer.",
    )
    parser.add_argument(
        '--enable_clipping',
        action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--prototypes",
        type=str,
        default="hyperbolic",
        help="prototypes can either be hyperbolic like poincare and entailment or hyperspherical with fixed prototypes",
    )
    parser.add_argument(
        "--scale_factor",
        type=float,
        default=0.95,
        help="The scaling factor for scaling prototypes",
    )
    parser.add_argument(
        "--embedding_dir",
        type=str,
        default="./embeddings/entailment/cifar100_tejaswi",
        help="this arguments shows where the embedding is located",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="multisteplr",
        help="the learning rate scheduler is either multisteplr or cosineannealinglr"
    )
    parser.add_argument(
        "--memory_size",
        type=int,
        default=2000,
        help="The number of images that can be kept in memory",
    )
    parser.add_argument(
        '--enable_pretraining',
        action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--pretrained_model",
        type=str,
        default="ResNet34_Weights.IMAGENET1K_V1",
        help="ResNet34_Weights.IMAGENET1K_V1, Wide_ResNet50_2_Weights.IMAGENET1K_V2, RegNet_X_16GF_Weights.IMAGENET1K_V2"
    )
    parser.add_argument(
        '--fixed_backbone',
        action=argparse.BooleanOptionalAction)
    parser.add_argument(
        '--n_trainable_layers',
        type=int,
        default=0,
        help="if fixed_backbone is true, only the last n layers are trained plus classifier"
    )
    parser.add_argument(
        "--level",
        type=str,
        default="instance-level",
        help="instance-level, class-level or super-class-level"
    )
    args = parser.parse_args()
    # arguments for ICaRL: egoobject_icarl_15e_sigmoid.sh
    # args.val = True
    # args.EXP_NAME = "egoobject_icarl_best"
    # args.baseline = "icarl"
    # args.n_experiences = 15
    # args.batch_size = 1
    # args.benchmark = "egoobjects_challenge"
    # args.distil_type = "sigmoid"
    # args.distil_type_ce = "ce2"
    # args.lamb = 1
    # args.c = 10
    # args.evaluation = "NCM"
    # args.embedding_dir = "../embeddings/entailment/egoobject_entailment_dim64_150_50_separated_lr1_500e"
    # args.lr = 2
    # args.temperature = 0.1
    # args.emb_size = 64
    # args.memory_size = 3500
    # arguments for DER: egoobject_der.sh
    # args.val = True
    # args.EXP_NAME = "egoobject_der"
    # args.baseline = "der"
    # args.n_experiences = 15
    # args.batch_size = 1
    # args.benchmark = "egoobjects_challenge"
    # args.memory_size = 3500
    # args.lr_scheduler = "cosineannealinglr"
    # args.lr = 0.03
    # arguments for HyperCLIC: egoobject_hypericarl_15e_ce2_lr001
    # args.val = True
    # arguments for icarl with cifar100: cifar100_icarl_best.sh
    # args.val = True
    # args.EXP_NAME = "cifar100_icarl_best"
    # args.baseline = "icarl"
    # args.batch_size = 128
    # args.train_epochs = 100
    # args.benchmark = "cifar100"
    # args.n_experiences = 10
    # args.lr = 2
    print(args)
    main(args)