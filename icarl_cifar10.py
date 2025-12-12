import datetime
import time
from os.path import expanduser

import argparse
import numpy as np
import random
import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR
from torchvision import transforms
from torchvision.datasets import CIFAR10

from avalanche.benchmarks.generators import nc_benchmark
from avalanche.benchmarks.utils import AvalancheDataset
from avalanche.evaluation.metrics import accuracy_metrics, loss_metrics, \
    timing_metrics, forgetting_metrics, cpu_usage_metrics, confusion_matrix_metrics, disk_usage_metrics
from avalanche.logging import TensorboardLogger, TextLogger
from avalanche.logging.interactive_logging import InteractiveLogger
from avalanche.models import IcarlNet, make_icarl_net, initialize_icarl_net
from avalanche.training.plugins import EvaluationPlugin
from avalanche.training.plugins.lr_scheduling import LRSchedulerPlugin
from avalanche.training.supervised.icarl import ICaRL
from examples.icarl import get_dataset_per_pixel_mean, icarl_cifar100_augment_data


def reproduce(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False


def run_experiment(config):
    start_time = time.time()

    per_pixel_mean = get_dataset_per_pixel_mean(
        CIFAR10(
            expanduser("~") + "/.avalanche/data/cifar10/",
            train=True,
            download=True,
            transform=transforms.Compose([transforms.ToTensor()]),
        )
    )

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

    scenario = nc_benchmark(
        train_dataset=train_set,
        test_dataset=test_set,
        n_experiences=config.nb_exp,
        task_labels=False,
        seed=config.seed,
        shuffle=True,
        fixed_class_order=config.fixed_class_order,
    )

    evaluator = EvaluationPlugin(
        accuracy_metrics(minibatch=True, epoch=True, experience=True, stream=True),
        loss_metrics(minibatch=True, epoch=True, experience=True, stream=True),
        timing_metrics(epoch=False, epoch_running=True, experience=True, stream=True),
        forgetting_metrics(experience=True, stream=True),
        cpu_usage_metrics(experience=False),
        confusion_matrix_metrics(num_classes=scenario.n_classes, save_image=True, stream=True),
        disk_usage_metrics(minibatch=False, epoch=False, experience=False, stream=False),
        # collect_all=True,
        loggers=[InteractiveLogger(), TextLogger(open(f'./output/baseline/{config.EXP_NAME}/log.txt', 'a')),
                 TensorboardLogger(
                     tb_log_dir=f'./output/baseline/{config.EXP_NAME}/exp_' + datetime.datetime.now().isoformat())],
    )

    model: IcarlNet = make_icarl_net(num_classes=10)
    model.apply(initialize_icarl_net)

    optim = SGD(
        model.parameters(),
        lr=config.lr_base,
        weight_decay=config.wght_decay,
        momentum=0.9,
    )
    sched = LRSchedulerPlugin(
        MultiStepLR(optim, config.lr_milestones, gamma=1.0 / config.lr_factor)
    )

    device = torch.device(
        f"cuda:{args.cuda}"
        if args.cuda >= 0 and torch.cuda.is_available()
        else "cpu"
    )

    strategy = ICaRL(
        model.feature_extractor,
        model.classifier,
        optim,
        config.memory_size,
        buffer_transform=transforms.Compose([icarl_cifar100_augment_data]),
        fixed_memory=True,
        train_mb_size=config.batch_size,
        train_epochs=config.epochs,
        eval_mb_size=config.batch_size,
        plugins=[sched],
        device=device,
        evaluator=evaluator,
    )

    for i, exp in enumerate(scenario.train_stream):
        eval_exps = [e for e in scenario.test_stream][: i + 1]
        strategy.train(exp, num_workers=4)
        strategy.eval(eval_exps, num_workers=4)

    execution_time = time.time() - start_time
    print('Execution time:', time.strftime("%H:%M:%S", time.gmtime(execution_time)))


class Config(dict):
    def __getattribute__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value


if __name__ == "__main__":
    config = Config()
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
        help="Select zero-indexed cuda device. -1 to use CPU.",
    )
    parser.add_argument(
        "--nb_exp",
        type=int,
        default=10,
        help="The number of experiences during training.",
    )
    parser.add_argument(
        "--memory_size",
        type=int,
        default=2000,
        help="The memory size.",
    )
    parser.add_argument(
        "--lr_base",
        type=float,
        default=2.0,
        help="The learning rate.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="The batch size for training.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=70,
        help="The number of training epochs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=100,
        help="The number of training epochs.",
    )

    args = parser.parse_args()
    args.lr_milestones = [49, 63]
    args.lr_factor = 5.0
    args.wght_decay = 0.00001
    args.fixed_class_order = None
    reproduce(args.seed)
    run_experiment(args)
