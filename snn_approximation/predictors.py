"""LISTA の符号更新を近似する SNN と ReLU の予測器。"""

import torch
from torch import nn


# 膜電位を更新し、発火の有無とリセット後の膜電位を返す。
def lif_step(current, membrane, threshold=1.0, decay=0.75):
    membrane = decay * membrane + current
    over_threshold = membrane - threshold
    spike = (over_threshold >= 0).to(current.dtype)
    if torch.is_grad_enabled():
        surrogate = over_threshold / (1.0 + 4.0 * over_threshold.abs())
        spike = spike + (surrogate - surrogate.detach())
    return spike, membrane - threshold * spike.detach()


# 現在の符号と直前の更新量から、補正後の符号を予測する共通部分。
class CodeUpdate(nn.Module):

    # 符号の補正に使う畳み込み層とスケールを初期化する。
    def __init__(self, channels):
        super().__init__()
        self.input = nn.Conv2d(2 * channels, 16, 1)
        self.output = nn.Conv2d(16, channels, 1, bias=False)
        nn.init.zeros_(self.output.weight)
        self.scale = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.register_buffer("code_scale", torch.tensor(1.0))

    # 中間層の活性化を使って残差を求め、補正後の符号を返す。
    def forward(self, previous, current):
        delta = current - previous
        normalized = torch.cat((current, delta), dim=1) / self.code_scale
        drive = self.input(normalized)
        correction = self.output(self.activate(drive)) * self.code_scale
        return (current + self.scale * delta + correction).relu()


# LIF ニューロンを使って中間層を活性化する予測器。
class SpikingUpdate(CodeUpdate):
    # 2 ステップ分の発火を平均する。
    def activate(self, drive):
        first, membrane = lif_step(drive, 0.0)
        second, _ = lif_step(drive, membrane)
        return (first + second) * 0.5


# ReLU を使って中間層を活性化する予測器。
class ReLUUpdate(CodeUpdate):
    # 中間層の負の出力を 0 にする。
    def activate(self, drive):
        return drive.relu()
