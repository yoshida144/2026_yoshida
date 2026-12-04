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
        drive = self.input_drive(current, delta)
        correction = self.output(self.activate(drive)) * self.code_scale
        return (current + self.scale * delta + correction).relu()

    # 符号と更新量を正規化して中間層への入力電流を求める。
    def input_drive(self, current, delta):
        normalized = torch.cat((current, delta), dim=1) / self.code_scale
        return self.input(normalized)


# LIF ニューロンを使って中間層を活性化する予測器。
class SpikingUpdate(CodeUpdate):
    # 予測器ごとに全ニューロンで共有する発火閾値を用意する。
    def __init__(self, channels):
        super().__init__(channels)
        self.log_firing_threshold = nn.Parameter(torch.zeros(()))
        self.register_buffer("membrane_decay", torch.tensor(0.75))
        self.register_load_state_dict_pre_hook(self.restore_legacy_threshold)

    # 閾値を持たない旧形式の重みは当時の固定値 1.0 で読み込む。
    @staticmethod
    def restore_legacy_threshold(module, state_dict, prefix, *_):
        key = prefix + "log_firing_threshold"
        state_dict.setdefault(key, torch.zeros_like(module.log_firing_threshold))

        old_decay = state_dict.pop(prefix + "decay_logit", None)
        state_dict.setdefault(
            prefix + "membrane_decay",
            old_decay.sigmoid() if old_decay is not None else torch.full_like(module.membrane_decay, 0.75),
        )

    # 閾値を正の値に保つ。
    @property
    def firing_threshold(self):
        return self.log_firing_threshold.exp()

    # 学習の開始時から発火できるよう、代表バッチの入力電流で閾値を初期化する。
    @torch.no_grad()
    def initialize_firing_threshold(self, previous, current):
        drive = self.input_drive(current, current - previous)
        positive_drive = drive[drive > 0]
        if positive_drive.numel():
            threshold = positive_drive.median()
        else:
            threshold = drive.new_tensor(0.005)
            self.input.bias.add_(2 * threshold - drive.max())
        self.log_firing_threshold.copy_(threshold.log())

    # 学習可能な閾値を使って 2 ステップ分の発火を平均する。
    def activate(self, drive):
        threshold = self.firing_threshold
        decay = self.membrane_decay
        first, membrane = lif_step(drive, 0.0, threshold=threshold, decay=decay)
        second, _ = lif_step(drive, membrane, threshold=threshold, decay=decay)
        return (first + second) * 0.5


# ReLU を使って中間層を活性化する予測器。
class ReLUUpdate(CodeUpdate):
    # 中間層の負の出力を 0 にする。
    def activate(self, drive):
        return drive.relu()
