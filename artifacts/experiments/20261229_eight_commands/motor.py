"""December's motor (december.py: 20261224_maze_motor/motor.py at commit e85fcfc5), which also learns to say what it means to do after its next command: eight in all, each with an output layer of its
own, from the same thought (Dreamer 4's multi-token prediction, 2509.24527, Eq. 9). Nothing reads the later seven: it acts on the first, as before."""
import torch
import torch.nn as nn

import december

STEPS = 8


class Motor(december.Motor):
    def __init__(self, cfg, world):
        super().__init__(cfg, world)                                     # (first: its weights are drawn as December's were)
        self.commands = world["data"]["actions"]
        self.later = nn.Linear(self.out.in_features, (STEPS - 1) * self.commands)
        nn.init.zeros_(self.later.weight), nn.init.zeros_(self.later.bias)                 # as `out`
        self.out.register_forward_pre_hook(lambda m, x: self.thoughts.append(x[0]))

    def forward(self, *a, **k):
        """December's answer, unchanged. self.ahead: the logits of the seven commands after it [B, S, 7, commands]."""
        self.thoughts = []
        said = super().forward(*a, **k)                                  # it speaks twice: from the final thought, then from its first guess
        with torch.autocast("cuda", torch.bfloat16):
            self.ahead = self.later(self.thoughts[0]).unflatten(-1, (STEPS - 1, self.commands)).float()
        return said
