import unittest
from unittest.mock import patch

import numpy as np
import torch

import train
from dgp import generate_responses, generate_shared, seeds_for
from model import architecture, build_model, check_loss, checkLoss, clip_neural_weights
from run_simulation import DEFAULTS
from tune import configurations, winner


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        data = generate_shared(1000, seeds_for(8, 1000, 3), DEFAULTS)
        y = generate_responses(data, "original")["Y"]
        cls.split = train.prepare_split(data["X"], data["Z"], y, data["train_idx"],
                                        data["validation_idx"], "cpu")
        cls.hp = configurations(DEFAULTS["reduced_grid"])[0]
        cls.seeds = seeds_for(8, 1000, 3, 1)

    def test_median_loss_and_grid(self):
        y = torch.tensor([[1.], [-2.], [0.], [4.]])
        pred = torch.tensor([[3.], [-2.], [-5.], [1.]])
        expected = 0.5 * (2 + 0 + 5 + 3) / 4
        self.assertEqual(check_loss(pred, y).item(), expected)
        self.assertEqual(checkLoss()(pred, y).item(), expected)
        grid = configurations(DEFAULTS["full_grid"])
        self.assertEqual(len(grid), 384)
        self.assertEqual(len({tuple(hp.values()) for hp in grid}), 384)
        self.assertEqual({hp["depth"] for hp in grid}, {1, 2, 3, 5})
        self.assertEqual({hp["width"] for hp in grid}, {16, 32, 64})
        self.assertEqual({hp["epochs"] for hp in grid}, {200, 500})
        self.assertEqual({hp["batch_size"] for hp in grid}, {64, 128})
        self.assertEqual({hp["patience"] for hp in grid}, {200, 300})
        self.assertEqual({hp["learning_rate"] for hp in grid}, {0.001, 0.005, 0.01, 0.05})
        rows = [{"candidate": i, "best_validation_loss": v,
                 "status": "failed" if i == 4 else "completed"}
                for i, v in enumerate([0.8, 0.3, 0.3, 0.01], 1)]
        self.assertEqual(winner(rows)["candidate"], 2)

    def test_joint_updates_and_fixed_masks(self):
        hp = {**self.hp, "depth": 2, "epochs": 1}
        init = build_model(architecture(hp, DEFAULTS), self.seeds)
        before = init.state_dict()
        result = train.fit_candidate(self.split, hp, DEFAULTS, self.seeds, [])
        after = result["state_dict"]
        self.assertFalse(torch.equal(before["linLinear.weight"], after["linLinear.weight"]))
        self.assertFalse(torch.equal(before["nonparLinearEnd.weight"], after["nonparLinearEnd.weight"]))
        self.assertEqual(result["architecture"]["hidden_layers"], 3)
        self.assertEqual(len(result["mask_keys"]), 2)
        for layer, key in zip(init.nonparLinearList, result["mask_keys"]):
            self.assertFalse(layer.mask.requires_grad)
            self.assertTrue(torch.equal(before[key], after[key]))
            masked = after[key] == 0
            self.assertTrue(masked.any() and (~masked).any())
            weight = key.replace(".mask", ".weight")
            self.assertTrue(torch.equal(before[weight][masked], after[weight][masked]))
        group = result["optimizer_state_dict"]["param_groups"][0]
        self.assertEqual(group["betas"], (0.9, 0.99))
        self.assertEqual(len(group["params"]), sum(p.requires_grad for p in init.parameters()))

    def test_patience_ties_and_restoration(self):
        real_metrics = train.epoch_metrics
        states = []
        scores = iter([0.5, 0.5, 0.7, 0.1])

        def controlled(net, split, epoch):
            states.append({name: value.clone() for name, value in net.state_dict().items()})
            return {**real_metrics(net, split, epoch), "validation_loss": next(scores)}

        with patch("train.epoch_metrics", side_effect=controlled):
            result = train.fit_candidate(self.split, self.hp, DEFAULTS, self.seeds, [])
        self.assertEqual(result["best_epoch"], 2)
        self.assertEqual(result["epochs_completed"], 3)
        self.assertTrue(result["stopped_early"])
        for key, value in result["state_dict"].items():
            self.assertTrue(torch.equal(value, states[1][key]))
        steps = 2 * int(np.ceil(len(self.split.train[0]) / self.hp["batch_size"]))
        for state in result["optimizer_state_dict"]["state"].values():
            self.assertEqual(int(state["step"]), steps)

    def test_clipping_scope(self):
        net = build_model(architecture(self.hp, DEFAULTS), self.seeds)
        with torch.no_grad():
            for name, value in net.named_parameters():
                if value.requires_grad:
                    value.fill_(-3.0 if name.endswith("bias") else 2.0)
        original_mask = net.nonparLinearList[0].mask.clone()
        clip_neural_weights(net)
        self.assertTrue(torch.all(net.linLinear.weight == 2))
        self.assertTrue(torch.equal(original_mask, net.nonparLinearList[0].mask))
        for layer in (net.nonparLinear1, *net.nonparLinearList, net.nonparLinearEnd):
            self.assertTrue(torch.all(layer.weight == 1))
            self.assertTrue(torch.all(layer.bias == -1))
