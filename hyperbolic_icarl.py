import copy
import itertools
from typing import TYPE_CHECKING, Optional, List
import torch
from torch.optim import Optimizer

# from avalanche.benchmarks.utils import (
#     AvalancheConcatDataset,
#     AvalancheTensorDataset,
#     AvalancheSubset,
# )
from avalanche.benchmarks.utils import (
    _make_taskaware_tensor_classification_dataset,
    _taskaware_classification_subset,
)
from avalanche.benchmarks.utils.utils import concat_datasets
from math import ceil

from avalanche.models import TrainEvalModel, NCMClassifier
from avalanche.training.plugins import EvaluationPlugin
from avalanche.training.plugins.evaluation import default_evaluator
from avalanche.training.losses import ICaRLLossPlugin
from torch.nn import BCELoss, CrossEntropyLoss
from avalanche.training.plugins.strategy_plugin import SupervisedPlugin
from torch.nn import Module
from torch.utils.data import DataLoader
# from avalanche.training.templates.supervised import SupervisedTemplate
from avalanche.training.templates import SupervisedTemplate
from avalanche.training.supervised.icarl import ICaRL
import geoopt
from devkit_tools.utils import load_json, unpickle, clip
import numpy as np
from torch.utils.tensorboard import SummaryWriter


class ICaRLHyperbolicLossPlugin(SupervisedPlugin):
    """
    ICaRLHyperbolicLossPlugin
    Similar to the Knowledge Distillation Loss. Works as follows:
        The target is constructed by taking the one-hot vector target for the
        current sample and assigning to the position corresponding to the
        past classes the output of the old model on the current sample.
        Doesn't work if classes observed in previous experiences might be
        observed again in future training experiences.
    """

    def __init__(self, cfg, device=None):
        super().__init__()
        self.criterion = BCELoss(reduction='sum')
        # self.criterion = CrossEntropyLoss()
        # self.criterion = BCELoss()
        self.cfg = cfg
        self.lamb = cfg.lamb
        if cfg.enable_lambda_ablation:
            self.enable_lambda_ablation = True
        else:
            self.enable_lambda_ablation = False

        self.manifold = geoopt.PoincareBallExact(c=cfg.c)

        self.old_classes = []
        self.old_model = None
        self.old_logits = None
        # self.writer = SummaryWriter(f"../output/baseline/{cfg.EXP_NAME}/mina/", filename_suffix="")

    def before_forward(self, strategy, **kwargs):
        if self.old_model is not None:
            with torch.no_grad():
                self.old_logits = self.old_model(strategy.mb_x)

    def __call__(self, hyp_logits, targets, exp_mapped_logits=None):
        # hyp_logits.shape torch.Size([batch, 64]) all_prototypes.shape torch.Size([num_classes, 64])
        # logits.shape torch.Size([batch, num_classes])
        # logits = -self.manifold.dist(hyp_logits[:, None, :], self.all_prototypes) #/ self.temperature
        # print(hyp_logits[:, None, :].shape, self.all_prototypes.shape)
        #  todo: linear layer to 8 and embeddings of 8
        # print(f"targets: {targets}")
        loss = torch.nn.functional.cross_entropy(hyp_logits, targets)

        if self.old_logits is not None:
            # print(f"loss: {loss}")
            # predictions = torch.sigmoid(hyp_logits)
            # old_predictions = torch.sigmoid(self.old_logits)
            # print(f"sigmoid: {self.criterion(predictions[:, self.old_classes], old_predictions[:, self.old_classes])}")
            # print(f"mse: {torch.mean(torch.pow(hyp_logits[:, self.old_classes] - self.old_logits[:, self.old_classes], 2))}")
            # normalized_new_dists = torch.nn.functional.log_softmax(hyp_logits[:, self.old_classes], dim=1)
            # normalized_old_dists = torch.nn.functional.softmax(self.old_logits[:, self.old_classes], dim=1)
            # print(f"ce2: {-torch.mean(torch.sum(normalized_old_dists * normalized_new_dists, dim=1))}")
            # normalized_new_dists = torch.nn.functional.log_softmax(hyp_logits[:, self.old_classes], dim=1)
            # normalized_old_dists = torch.nn.functional.log_softmax(self.old_logits[:, self.old_classes], dim=1)
            # print(f"kl: {torch.nn.functional.kl_div(normalized_new_dists, normalized_old_dists, log_target=True)}")
            # sigmoid
            if self.cfg.distil_type == "sigmoid":
                predictions = torch.sigmoid(hyp_logits)
                old_predictions = torch.sigmoid(self.old_logits)
                distil_loss = self.criterion(predictions[:, self.old_classes], old_predictions[:, self.old_classes])
                # self.writer.add_scalar(f"Loss_MB/", distil_loss)
                # loss = self.lamb * distil_loss + (1-self.lamb) * loss
                loss += self.lamb * distil_loss
            # mse:
            elif self.cfg.distil_type == "mse":
                distil_loss = torch.mean(torch.pow(hyp_logits[:, self.old_classes] - self.old_logits[:, self.old_classes], 2))
                # distil_loss = self.lamb * torch.mean(torch.pow(self.manifold.dist(exp_mapped_logits, self.old_expmapped_logits), 2))
                # print(f"distillation loss/", distil_loss)
                # loss = self.lamb * distil_loss + (1-self.lamb) * loss
                loss += self.lamb * distil_loss
            # softmax and crossentropy
            elif self.cfg.distil_type == "softmax_crossentropy":
                # cross entropy = -sum(p(x)log(q(x)))
                # q(x): model's predicted probability distribution; p(x): model's correct probability distribution
                # I'm taking the softmax over the logits
                # logits are the raw values, after that, there is softmax that makes the proabilities
                if self.cfg.distil_type_ce == "ce1":
                    normalized_new_dists = torch.nn.functional.softmax(hyp_logits[:, self.old_classes], dim=1)
                    normalized_old_dists = torch.nn.functional.softmax(self.old_logits[:, self.old_classes], dim=1)
                    distil_loss = torch.nn.functional.cross_entropy(normalized_new_dists, normalized_old_dists)
                    # loss = self.lamb * distil_loss + (1-self.lamb) * loss
                    loss += self.lamb * distil_loss
                    # self.writer.add_scalar(f"Loss_MB/", distil_loss)
                elif self.cfg.distil_type_ce == "ce2":
                    normalized_new_dists = torch.nn.functional.log_softmax(hyp_logits[:, self.old_classes], dim=1)
                    normalized_old_dists = torch.nn.functional.softmax(self.old_logits[:, self.old_classes], dim=1)
                    distil_loss = -torch.mean(torch.sum(normalized_old_dists * normalized_new_dists, dim=1))
                    if self.enable_lambda_ablation:
                        loss = self.lamb * distil_loss + (1-self.lamb) * loss
                    else:
                        loss += self.lamb * distil_loss
                    # self.writer.add_scalar(f"Loss_MB/", distil_loss)

            # softmax and KL
            elif self.cfg.distil_type == "softmax_KL":
                normalized_new_dists = torch.nn.functional.log_softmax(hyp_logits[:, self.old_classes], dim=1)
                normalized_old_dists = torch.nn.functional.log_softmax(self.old_logits[:, self.old_classes], dim=1)
                distil_loss = torch.nn.functional.kl_div(normalized_new_dists, normalized_old_dists, log_target=True)
                # loss = self.lamb * distil_loss + (1-self.lamb) * loss
                loss += self.lamb * distil_loss
                # self.writer.add_scalar(f"Loss_MB/", distil_loss)
                # log_target: A flag indicating whether target is passed in the log space.
                # It is recommended to pass certain distributions (like softmax)
                # in the log space to avoid numerical issues caused by explicit log. Default: False
            if distil_loss < 1:
                print(f"distillation loss is {distil_loss}!!")
            self.old_logits = None

        return loss

    def after_training_exp(self, strategy, **kwargs):
        if self.old_model is None:
            old_model = copy.deepcopy(strategy.model)
            # old_model.eval()
            self.old_model = old_model.to(strategy.device)

        self.old_model.load_state_dict(strategy.model.state_dict())

        self.old_classes += np.unique(
            strategy.experience.dataset.targets
        ).tolist()


class TrainEvalModelHyp(TrainEvalModel):
    """
    TrainEvalModel.
    This module allows to wrap together a common feature extractor and
    two classifiers: one used during training time and another
    used at test time. The classifier is switched when `self.adaptation()`
    is called.
    """

    def __init__(self, cfg, feature_extractor, train_classifier, eval_classifier):
        """
        :param feature_extractor: a differentiable feature extractor
        :param train_classifier: a differentiable classifier used
            during training
        :param eval_classifier: a classifier used during testing.
            Doesn't have to be differentiable.
        """
        super().__init__(feature_extractor, train_classifier, eval_classifier)
        self.manifold = geoopt.PoincareBallExact(c=cfg.c)
        self.cfg = cfg

    def forward(self, x):
        if self.training:
            x = self.feature_extractor(x)
            if self.cfg.enable_clipping:
                x = clip(x, self.cfg.r)
            x = self.manifold.expmap0(x)
            return self.train_classifier(x)
        else:
            x = self.feature_extractor(x)
            # print(f"class means shape: {self.eval_classifier.class_means.shape}")
            return self.eval_classifier(x)
        # return self.classifier(x)


class HyperICaRL(SupervisedTemplate):
    """Hyperbolic iCaRL Strategy.

    This strategy does not use task identities.
    """

    def __init__(
        self,
        cfg,
        feature_extractor: Module,
        classifier: Module,
        optimizer: Optimizer,
        memory_size,
        buffer_transform,
        fixed_memory,
        train_mb_size: int = 1,
        train_epochs: int = 1,
        eval_mb_size: int = None,
        device=None,
        plugins: Optional[List[SupervisedPlugin]] = None,
        evaluator: EvaluationPlugin = default_evaluator,
        eval_every=-1,
        # class_means=None
    ):
        """Init.

        :param feature_extractor: The feature extractor.
        :param classifier: The differentiable classifier that takes as input
            the output of the feature extractor.
        :param optimizer: The optimizer to use.
        :param memory_size: The nuber of patterns saved in the memory.
        :param buffer_transform: transform applied on buffer elements already
            modified by test_transform (if specified) before being used for
             replay
        :param fixed_memory: If True a memory of size memory_size is
            allocated and partitioned between samples from the observed
            experiences. If False every time a new class is observed
            memory_size samples of that class are added to the memory.
        :param train_mb_size: The train minibatch size. Defaults to 1.
        :param train_epochs: The number of training epochs. Defaults to 1.
        :param eval_mb_size: The eval minibatch size. Defaults to 1.
        :param device: The device to use. Defaults to None (cpu).
        :param plugins: Plugins to be added. Defaults to None.
        :param evaluator: (optional) instance of EvaluationPlugin for logging
            and metric computations.
        :param eval_every: the frequency of the calls to `eval` inside the
            training loop. -1 disables the evaluation. 0 means `eval` is called
            only at the end of the learning experience. Values >0 mean that
            `eval` is called every `eval_every` epochs and at the end of the
            learning experience.
        """
        if cfg.evaluation == "NCM":
            model = TrainEvalModelHyp(
                cfg,
                feature_extractor,
                train_classifier=classifier,
                eval_classifier=NCMClassifier(normalize=True),
            )
        elif cfg.evaluation == "NHP":
            model = TrainEvalModelHyp(
                cfg,
                feature_extractor,
                train_classifier=classifier,
                eval_classifier=NHPClassifier(cfg, device=device),
            )
        criterion = ICaRLHyperbolicLossPlugin(cfg, device=device)
        icarl = _ICaRLPlugin(memory_size, buffer_transform, fixed_memory)

        if plugins is None:
            plugins = [icarl]
        else:
            plugins += [icarl]

        if isinstance(criterion, SupervisedPlugin):
            plugins += [criterion]

        super().__init__(
            model,
            optimizer,
            criterion=criterion,
            train_mb_size=train_mb_size,
            train_epochs=train_epochs,
            eval_mb_size=eval_mb_size,
            device=device,
            plugins=plugins,
            evaluator=evaluator,
            eval_every=eval_every,
        )


class _ICaRLPlugin(SupervisedPlugin):
    """
    iCaRL Plugin.
    iCaRL uses nearest class exemplar classification to prevent
    forgetting to occur at the classification layer. The feature extractor
    is continually learned using replay and distillation. The exemplars
    used for replay and classification are selected through herding.
    This plugin does not use task identities.
    """

    def __init__(self, memory_size, buffer_transform=None, fixed_memory=True):
        """
        :param memory_size: amount of patterns saved in the memory.
        :param buffer_transform: transform applied on buffer elements already
            modified by test_transform (if specified) before being used for
             replay
        :param fixed_memory: If True a memory of size memory_size is
            allocated and partitioned between samples from the observed
            experiences. If False every time a new class is observed
            memory_size samples of that class are added to the memory.
        """
        super().__init__()

        self.memory_size = memory_size
        self.buffer_transform = buffer_transform
        self.fixed_memory = fixed_memory

        self.x_memory = []
        self.y_memory = []
        self.order = []

        self.observed_classes = []
        self.class_means = {}
        self.embedding_size = None
        self.output_size = None
        self.input_size = None

    def after_train_dataset_adaptation(
        self, strategy: "SupervisedTemplate", **kwargs
    ):
        if strategy.clock.train_exp_counter != 0:
            memory = _make_taskaware_tensor_classification_dataset(
                torch.cat(self.x_memory).cpu(),
                list(itertools.chain.from_iterable(self.y_memory)),
                transform=self.buffer_transform,
                target_transform=None,
            )

            strategy.adapted_dataset = concat_datasets(
                (strategy.adapted_dataset, memory)
            )

    def before_training_exp(self, strategy: "SupervisedTemplate", **kwargs):
        assert strategy.experience is not None
        tid = strategy.clock.train_exp_counter
        benchmark = strategy.experience.benchmark

        nb_cl = benchmark.n_classes_per_exp[tid]
        previous_seen_classes = sum(benchmark.n_classes_per_exp[:tid])
        self.observed_classes.extend(
            benchmark.classes_order[
                previous_seen_classes : previous_seen_classes + nb_cl
            ]
        )
        # strategy.experience.classes_in_this_experience
        # self.observed_classes = strategy.experience.classes_seen_so_far

    def before_forward(self, strategy: "SupervisedTemplate", **kwargs):
        if self.input_size is None:
            with torch.no_grad():
                self.input_size = strategy.mb_x.shape[1:]
                self.output_size = strategy.model(strategy.mb_x).shape[1]
                self.embedding_size = strategy.model.feature_extractor(
                    strategy.mb_x
                ).shape[1]

    def after_training_exp(self, strategy: "SupervisedTemplate", **kwargs):
        strategy.model.eval()

        self.construct_exemplar_set(strategy)
        self.reduce_exemplar_set(strategy)
        self.compute_class_means(strategy)
        strategy.model.train()

    def compute_class_means(self, strategy):
        # print(f"1: {self.class_means}")
        if self.class_means == {}:
            n_classes = sum(strategy.experience.benchmark.n_classes_per_exp)
            # print(f"2: n_classes: {n_classes}")
            self.class_means = {
                c_id: torch.zeros(self.embedding_size, device=strategy.device)
                for c_id in range(n_classes)
            }
            # print(f"3: {self.class_means}")

        # print(f"x_memory: {self.x_memory}")
        for i, class_samples in enumerate(self.x_memory):
            label = self.y_memory[i][0]
            class_samples = class_samples.to(strategy.device)
            # print(f"4: {class_samples}")

            with torch.no_grad():
                mapped_prototypes = strategy.model.feature_extractor(
                    class_samples
                ).detach()
            D = mapped_prototypes.T
            D = D / torch.norm(D, dim=0)
            # print(f"5: {D}")
            if len(class_samples.shape) == 4:
                class_samples = torch.flip(class_samples, [3])

            with torch.no_grad():
                mapped_prototypes2 = strategy.model.feature_extractor(
                    class_samples
                ).detach()

            D2 = mapped_prototypes2.T
            D2 = D2 / torch.norm(D2, dim=0)
            # print(f"6: {D2}")
            div = torch.ones(class_samples.shape[0], device=strategy.device)
            div = div / class_samples.shape[0]
            # print(f"7: {div}")
            m1 = torch.mm(D, div.unsqueeze(1)).squeeze(1)
            m2 = torch.mm(D2, div.unsqueeze(1)).squeeze(1)
            # print(f"8: {m1}")
            # print(f"9: {m2}")
            # print(f"10: {label}")
            self.class_means[label] = (m1 + m2) / 2
            self.class_means[label] /= torch.norm(self.class_means[label])

        strategy.model.eval_classifier.replace_class_means_dict(self.class_means)
        # print(f"in compute_class_means, the class_means shape: {self.class_means}")

    def construct_exemplar_set(self, strategy: SupervisedTemplate):
        assert strategy.experience is not None
        tid = strategy.clock.train_exp_counter
        benchmark = strategy.experience.benchmark
        nb_cl = benchmark.n_classes_per_exp[tid]
        previous_seen_classes = sum(benchmark.n_classes_per_exp[:tid])

        if self.fixed_memory:
            nb_protos_cl = int(ceil(self.memory_size / len(self.observed_classes)))
        else:
            nb_protos_cl = self.memory_size
        new_classes = self.observed_classes[
                      previous_seen_classes: previous_seen_classes + nb_cl
                      ]

        dataset = strategy.experience.dataset
        targets = torch.tensor(dataset.targets)
        for iter_dico in range(nb_cl):
            cd = _taskaware_classification_subset(
                dataset, torch.where(targets == new_classes[iter_dico])[0]
            )
            collate_fn = cd.collate_fn if hasattr(cd, "collate_fn") else None

            eval_dataloader = DataLoader(
                cd.eval(), collate_fn=collate_fn, batch_size=strategy.eval_mb_size
            )

            class_patterns = []
            mapped_prototypes = []
            for idx, (class_pt, _, _) in enumerate(eval_dataloader):
                class_pt = class_pt.to(strategy.device)
                class_patterns.append(class_pt)
                with torch.no_grad():
                    mapped_pttp = strategy.model.feature_extractor(class_pt).detach()
                mapped_prototypes.append(mapped_pttp)

            class_patterns_tensor = torch.cat(class_patterns, dim=0)
            mapped_prototypes_tensor = torch.cat(mapped_prototypes, dim=0)

            D = mapped_prototypes_tensor.T
            D = D / torch.norm(D, dim=0)

            mu = torch.mean(D, dim=1)
            order = torch.zeros(class_patterns_tensor.shape[0])
            w_t = mu

            i, added, selected = 0, 0, []
            while not added == nb_protos_cl and i < 1000:
                tmp_t = torch.mm(w_t.unsqueeze(0), D)
                ind_max = torch.argmax(tmp_t)

                if ind_max not in selected:
                    order[ind_max] = 1 + added
                    added += 1
                    selected.append(ind_max.item())

                w_t = w_t + mu - D[:, ind_max]
                i += 1

            pick = (order > 0) * (order < nb_protos_cl + 1) * 1.0
            self.x_memory.append(class_patterns_tensor[torch.where(pick == 1)[0]])
            self.y_memory.append(
                [new_classes[iter_dico]] * len(torch.where(pick == 1)[0])
            )
            self.order.append(order[torch.where(pick == 1)[0]])

    def reduce_exemplar_set(self, strategy: SupervisedTemplate):
        assert strategy.experience is not None
        tid = strategy.clock.train_exp_counter
        nb_cl = strategy.experience.benchmark.n_classes_per_exp

        if self.fixed_memory:
            nb_protos_cl = int(ceil(self.memory_size / len(self.observed_classes)))
        else:
            nb_protos_cl = self.memory_size

        for i in range(len(self.x_memory) - nb_cl[tid]):
            pick = (self.order[i] < nb_protos_cl + 1) * 1.0
            self.x_memory[i] = self.x_memory[i][torch.where(pick == 1)[0]]
            self.y_memory[i] = self.y_memory[i][: len(torch.where(pick == 1)[0])]
            self.order[i] = self.order[i][torch.where(pick == 1)[0]]


class NHPClassifier(torch.nn.Module):
    '''
    Nearest Hyperbolic Protypes Classifier
    '''
    def __init__(self, cfg, device):
        """
        :param class_mean: tensor of dimension (num_classes x feature_size)
            used to classify input patterns.
        """
        super().__init__()

        # if cfg.benchmark.startswith("egoobjects"):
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
        #
        # self.all_prototypes = prototype_embeddings[indices_prototypes.long()]
        # for prototype in self.all_prototypes:
        #     prototype *= 1 / (np.sqrt(cfg.c) * torch.linalg.norm(prototype, dim=-1)) * torch.tanh(
        #         np.sqrt(cfg.c) * torch.arctanh(torch.linalg.norm(prototype, dim=-1)))

        if cfg.prototypes == "hyperbolic":
            self.all_prototypes = torch.load(f"{cfg.embedding_dir}").to(device)
            for prototype in self.all_prototypes:
                prototype *= 1 / (np.sqrt(cfg.c))
        elif cfg.prototypes == "hyperspherical":
            self.all_prototypes = torch.from_numpy(np.load(f"{cfg.embedding_dir}")).float().to(device)
            self.all_prototypes *= cfg.scale_factor
        self.temperature = cfg.temperature
        self.manifold = geoopt.PoincareBallExact(c=cfg.c)
        self.cfg = cfg

    def forward(self, x):
        if self.cfg.enable_clipping:
            x = clip(x, self.cfg.r)
        x = self.manifold.expmap0(x)
        return -self.manifold.dist(x[:, None, :], self.all_prototypes) / self.temperature
        # pred_inter = (x.T / torch.norm(x.T, dim=0)).T
        # sqd = torch.cdist(self.class_means[:, :].T, pred_inter)
        # return (-sqd).T
