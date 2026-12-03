"""Single-GPU prefix-flow head, kept separate from policy weight synchronization."""

import os
from pathlib import Path

import torch


class PrefixFlow:
    def __init__(self, output_layer, hidden_size, device, lr, weight_decay, betas, clip_grad):
        with torch.random.fork_rng(devices=[]):
            self.head = torch.nn.Linear(hidden_size, 1, bias=True).to(device=device, dtype=torch.float32)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)
        self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=lr, betas=betas, weight_decay=weight_decay)
        self.clip_grad = clip_grad
        self.enabled = False
        self.latest = None
        self.hook = output_layer.register_forward_pre_hook(self._capture)

    def _capture(self, module, inputs):
        if self.enabled:
            if self.latest is not None:
                raise RuntimeError("Prefix-flow output was not consumed before the next forward pass.")
            hidden = inputs[0]
            if hidden.ndim != 3 or hidden.shape[1] != 1:
                raise ValueError(f"Expected packed hidden states [sequence, 1, hidden], got {hidden.shape}.")
            self.latest = self.head(hidden.float()).squeeze(-1).transpose(0, 1)

    def consume(self):
        if self.latest is None:
            raise RuntimeError("Policy forward did not produce prefix flows.")
        output = self.latest
        self.latest = None
        return output

    def prepare_step(self):
        self.optimizer.zero_grad(set_to_none=True)

    def check_gradients(self):
        for parameter in self.head.parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
                raise FloatingPointError("Prefix-flow head has missing or non-finite gradients.")
        norm = torch.nn.utils.clip_grad_norm_(self.head.parameters(), self.clip_grad)
        if not torch.isfinite(norm).item():
            raise FloatingPointError("Prefix-flow gradient norm is non-finite.")

    def step(self):
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def save(self, checkpoint_dir):
        path = Path(checkpoint_dir) / "gfn_flow.pt"
        temporary = path.with_suffix(".tmp")
        torch.save({"head": self.head.state_dict(), "optimizer": self.optimizer.state_dict()}, temporary)
        os.replace(temporary, path)

    def load(self, checkpoint_dir):
        path = Path(checkpoint_dir) / "gfn_flow.pt"
        if not path.is_file():
            raise FileNotFoundError(f"GFN checkpoint is missing prefix-flow state: {path}")
        state = torch.load(path, map_location=self.head.weight.device, weights_only=True)
        self.head.load_state_dict(state["head"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
