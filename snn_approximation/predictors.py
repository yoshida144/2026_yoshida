"""LISTA の符号更新を近似する SNN と ReLU の予測器。"""

import torch
from torch import nn
from torch.nn.utils import parametrize
from snntorch import Leaky, surrogate


class PositiveThreshold(nn.Module):
    def forward(self, log_threshold):
        return log_threshold.exp()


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

        fast_sigmoid = surrogate.fast_sigmoid(slope=4.0)

        def spike_grad(over_threshold):
            if torch.is_grad_enabled():
                # snnTorch の代理勾配を使い、従来どおり閾値ちょうどでも発火する。
                return fast_sigmoid(over_threshold) + (over_threshold == 0).to(over_threshold.dtype)
            return (over_threshold >= 0).to(over_threshold.dtype)

        self.lif = Leaky(
            beta=0.75, threshold=0.0, learn_threshold=True, spike_grad=spike_grad,
            reset_mechanism="none",
        )
        # 登録時の 0.0 は対数で保持する閾値で、発火判定の初期閾値は 1.0。
        parametrize.register_parametrization(self.lif, "threshold", PositiveThreshold())
        self.register_load_state_dict_pre_hook(self.restore_legacy_lif)

    @staticmethod
    def restore_legacy_lif(module, state_dict, prefix, *_):
        threshold_key = prefix + "lif.parametrizations.threshold.original"
        if threshold_key in state_dict:
            return
        state_dict[threshold_key] = state_dict.pop(
            prefix + "log_firing_threshold", torch.zeros_like(module.log_firing_threshold)
        )
        old_decay = state_dict.pop(prefix + "decay_logit", None)
        default_decay = old_decay.sigmoid() if old_decay is not None else torch.full_like(module.membrane_decay, 0.75)
        state_dict[prefix + "lif.beta"] = state_dict.pop(prefix + "membrane_decay", default_decay)
        for name in ("graded_spikes_factor", "reset_mechanism_val"):
            state_dict.setdefault(prefix + "lif." + name, getattr(module.lif, name))

    @property
    def log_firing_threshold(self):
        return self.lif.parametrizations.threshold.original

    @property
    def firing_threshold(self):
        return self.lif.threshold

    @property
    def membrane_decay(self):
        return self.lif.beta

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
        with parametrize.cached():
            first, membrane = self.lif(drive, torch.zeros_like(drive))
            # 1 回目の発火直後に閾値を引き、リセットの発火判定には勾配を流さない。
            membrane = membrane - self.firing_threshold * first.detach()
            second, _ = self.lif(drive, membrane)
        self.lif.mem = drive.new_empty(0)
        return (first + second) * 0.5


# ReLU を使って中間層を活性化する予測器。
class ReLUUpdate(CodeUpdate):
    # 中間層の負の出力を 0 にする。
    def activate(self, drive):
        return drive.relu()
