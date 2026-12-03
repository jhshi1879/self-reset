import importlib.util
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required for SubTB tests")
class SubTBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global module
        path = Path(__file__).resolve().parents[1] / "slime/slime/backends/megatron_utils/gfn_subtb.py"
        spec = importlib.util.spec_from_file_location("gfn_subtb", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

    def test_exact_balance_and_frozen_terminal_reward(self):
        forward = torch.tensor([-0.5, -0.7], requires_grad=True)
        reference = torch.tensor([-1.0, -0.2], requires_grad=True)
        # log R = -0.2; balanced flows satisfy log F_i + log P(i:T) = log R.
        flows = torch.tensor([1.0, 0.5], requires_grad=True)
        loss, reward = module.subtb_loss(forward, flows, reference, 1)
        self.assertAlmostEqual(reward.item(), -0.2, places=6)
        self.assertLess(loss.item(), 1e-12)
        loss.backward()
        self.assertIsNone(reference.grad)

    def test_weighted_subtrajectories_and_gradients(self):
        forward = torch.tensor([-0.4, -0.8], requires_grad=True)
        flows = torch.tensor([0.3, -0.1], requires_grad=True)
        reference = torch.tensor([-0.6, -0.2])
        loss, reward = module.subtb_loss(forward, flows, reference, 0, subtrajectory_lambda=0.5)
        # Residuals for [0,1], [1,2], [0,2].
        residuals = [0.3 - 0.4 - (-0.1), -0.1 - 0.8 - (-0.8), 0.3 - 1.2 - (-0.8)]
        expected = (residuals[0] ** 2 + residuals[1] ** 2 + 0.5 * residuals[2] ** 2) / 2.5
        self.assertAlmostEqual(loss.item(), expected, places=6)
        self.assertAlmostEqual(reward.item(), -0.8, places=6)
        loss.backward()
        self.assertGreater(forward.grad.abs().sum().item(), 0)
        self.assertGreater(flows.grad.abs().sum().item(), 0)

    def test_reward_temperature_and_invalid_inputs(self):
        forward, flow, ref = (torch.tensor([-0.5]), torch.tensor([0.0]), torch.tensor([-1.0]))
        _, reward = module.subtb_loss(forward, flow, ref, 1, beta=2, reward_temperature=2)
        self.assertEqual(reward.item(), 0.5)
        for kwargs in ({"reward_temperature": 0}, {"beta": -1},
                       {"subtrajectory_lambda": 0}, {"beta": math.nan}):
            with self.assertRaises(ValueError):
                module.subtb_loss(forward, flow, ref, 1, **kwargs)
        with self.assertRaises(ValueError):
            module.subtb_loss(forward, flow, torch.tensor([]), 1)
        with self.assertRaises(ValueError):
            module.subtb_loss(forward, flow, ref, 2)

    def test_two_terminal_tree_learns_reference_anchored_distribution(self):
        logits = torch.nn.Parameter(torch.zeros(2))
        root_flow = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.Adam([logits, root_flow], lr=0.1)
        reference = torch.log(torch.tensor([0.75, 0.25]))
        for _ in range(250):
            optimizer.zero_grad()
            log_probs = torch.log_softmax(logits, dim=0)
            loss = sum(module.subtb_loss(log_probs[i:i + 1], root_flow, reference[i:i + 1], i,
                                        beta=2.0)[0] for i in range(2))
            loss.backward()
            optimizer.step()
        expected = 0.25 * math.exp(2) / (0.75 + 0.25 * math.exp(2))
        self.assertAlmostEqual(torch.softmax(logits, dim=0)[1].item(), expected, places=4)

    def test_packed_prefix_alignment_and_mask_validation(self):
        flows = torch.arange(12.0).reshape(1, 12)
        slices = module.prefix_flow_slices(flows, [5, 4], [2, 1],
                                           [torch.ones(2), torch.ones(1)])
        self.assertEqual(slices[0].tolist(), [2, 3])
        self.assertEqual(slices[1].tolist(), [7])
        with self.assertRaises(ValueError):
            module.prefix_flow_slices(flows, [5], [2], [torch.tensor([1, 0])])
        with self.assertRaises(ValueError):
            module.prefix_flow_slices(flows, [2], [2], [torch.ones(2)])

    def test_prefix_head_updates_without_becoming_policy_weight(self):
        path = Path(__file__).resolve().parents[1] / "slime/slime/backends/megatron_utils/gfn_flow.py"
        spec = importlib.util.spec_from_file_location("gfn_flow", path)
        flow_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(flow_module)
        output = torch.nn.Linear(3, 5)
        rng = torch.get_rng_state().clone()
        flow = flow_module.PrefixFlow(output, 3, torch.device("cpu"), 0.1, 0.0, (0.9, 0.98), 1.0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        flow.prepare_step()
        hidden = torch.randn(4, 1, 3, requires_grad=True)
        flow.enabled = True
        logits = output(hidden)
        flow.enabled = False
        prefix = flow.consume()
        (prefix.square().sum() + prefix.sum() + logits.square().sum()).backward()
        flow.check_gradients()
        flow.step()
        self.assertGreater(flow.head.weight.abs().sum().item(), 0)
        self.assertEqual(set(output.state_dict()), {"weight", "bias"})
        with tempfile.TemporaryDirectory() as directory:
            flow.save(directory)
            self.assertTrue((Path(directory) / "gfn_flow.pt").is_file())
            expected = flow.head.weight.detach().clone()
            flow.head.weight.data.zero_()
            real_load = torch.load

            def load_trusted_test_checkpoint(path, *, map_location, weights_only):
                self.assertTrue(weights_only)
                return real_load(path, map_location=map_location)

            with patch.object(flow_module.torch, "load", load_trusted_test_checkpoint):
                flow.load(directory)
            self.assertTrue(torch.equal(flow.head.weight, expected))
            self.assertTrue(flow.optimizer.state)
            with self.assertRaises(FileNotFoundError):
                flow.load(str(Path(directory) / "missing"))

    def test_disk_backed_reference_preserves_weights_and_replaces_atomically(self):
        path = Path(__file__).resolve().parents[1] / "slime/slime/backends/megatron_utils/gfn_reference.py"
        spec = importlib.util.spec_from_file_location("gfn_reference", path)
        reference_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference_module)
        real_load = torch.load

        def load_trusted_test_tensor(file, *, map_location, weights_only):
            self.assertTrue(weights_only)
            return real_load(file, map_location=map_location)

        values = [("one", torch.arange(12).reshape(3, 4).to(torch.bfloat16)),
                  ("two", torch.tensor([2.0, -3.0]))]
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(reference_module.torch, "load", load_trusted_test_tensor):
                reference = reference_module.GFNReferenceWeights(directory, values)
                self.assertEqual(list(reference), ["one", "two"])
                self.assertTrue("one" in reference)
                self.assertTrue(torch.equal(reference["two"], values[1][1]))
                self.assertTrue(torch.equal(reference["one"], values[0][1]))
                with self.assertRaises(ValueError):
                    reference.replace([values[0], values[0]])
                self.assertTrue(torch.equal(reference["one"], values[0][1]))
                replacement = torch.tensor([4.0, 5.0])
                reference.replace([("new", replacement)])
                self.assertTrue(torch.equal(reference["new"], replacement))
                with self.assertRaises(KeyError):
                    reference["one"]
                reference.close()

    def test_packed_training_loss_backpropagates_through_policy_and_flow(self):
        source = (Path(__file__).resolve().parents[1]
                  / "slime/slime/backends/megatron_utils/loss.py").read_text()
        responses = "def get_responses(" + source.split("def get_responses(", 1)[1].split(
            "\ndef get_log_probs_and_entropy(", 1)[0]
        objective = "def gfn_subtb_loss_function(" + source.split("def gfn_subtb_loss_function(", 1)[1].split(
            "\ndef loss_function(", 1)[0]
        mpu = SimpleNamespace(get_context_parallel_world_size=lambda: 1,
                              get_tensor_model_parallel_world_size=lambda: 1,
                              get_tensor_model_parallel_group=lambda: None)

        def log_probs(logits, tokens, group, with_entropy):
            return torch.log_softmax(logits, -1).gather(-1, tokens.unsqueeze(-1)), None

        namespace = {"torch": torch, "mpu": mpu, "calculate_log_probs_and_entropy": log_probs,
                     "prefix_flow_slices": module.prefix_flow_slices, "subtb_loss": module.subtb_loss}
        exec("from __future__ import annotations\n" + responses + "\n" + objective, namespace)
        logits = torch.randn(1, 9, 4, requires_grad=True)
        flows = torch.randn(1, 9, requires_grad=True)
        batch = {"total_lengths": [5, 4], "response_lengths": [2, 1],
                 "loss_masks": [torch.ones(2), torch.ones(1)],
                 "unconcat_tokens": [torch.tensor([0, 1, 2, 3, 0]), torch.tensor([1, 0, 2, 1])],
                 "ref_log_probs": [torch.tensor([-0.5, -0.7]), torch.tensor([-1.0])],
                 "rewards": [1, 0]}
        args = SimpleNamespace(rollout_temperature=0.7, gfn_beta=1.0,
                               gfn_reward_temperature=1.0, gfn_subtrajectory_lambda=1.0)
        loss, metrics = namespace["gfn_subtb_loss_function"](args, batch, logits, flows)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(logits.grad.abs().sum().item(), 0)
        self.assertGreater(flows.grad.abs().sum().item(), 0)
        self.assertAlmostEqual(metrics["log_reward"].item(), -1.2, places=6)


if __name__ == "__main__":
    unittest.main()
