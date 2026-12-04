"""学習済みの LISTA 分類器で一部の反復更新を SNN または ReLU で近似する。"""
import argparse
import hashlib
import json
import re
from itertools import count
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import ML_CSC_Image_Classification
from predictors import ReLUUpdate, SpikingUpdate


SYSTEM_DIR = Path(__file__).resolve().parent
ROOT = SYSTEM_DIR.parent
CONFIG_DIR = SYSTEM_DIR / "json"
DATA_DIR = ROOT / "datasets"


PREDICTOR_TYPES = {"snn": SpikingUpdate, "relu": ReLUUpdate}


class AcceleratedLISTA(nn.Module):
    """LISTA の一部の更新を予測器で近似し、各層の最終更新は通常どおり行うモデル。"""

    # 教師モデルを固定し、近似対象の層ごとに指定された予測器を作る。
    def __init__(self, model, skipped_updates=1, approximate_layers=None, predictor_type="snn"):
        super().__init__()
        self.model = model.requires_grad_(False).eval()
        layers = model.feature_extractor.layers
        self.approximate_layers = tuple(approximate_layers or [len(layers)])
        predictor_class = PREDICTOR_TYPES[predictor_type]
        self.predictors = nn.ModuleDict({
            str(number): predictor_class(layers[number - 1].out_channels)
            for number in self.approximate_layers
        })
        self.skipped_updates = skipped_updates

    # 指定された層で近似更新を使いながら、画像の最終符号を求める。
    def run_codes(self, images, shortcuts=None):
        layers = self.model.feature_extractor.layers
        for index, layer in enumerate(layers):
            shortcut = shortcuts[str(index + 1)] if shortcuts is not None and str(index + 1) in shortcuts else None
            images, _ = layer(images, return_reconstruction=False,
                                      predict_penultimate=shortcut, skipped_updates=self.skipped_updates)
        return images

    # 最終符号を最大プーリングし、教師モデルの分類器でスコアを求める。
    def logits(self, code):
        return self.model.final_classifier(code.amax(dim=(2, 3)))

    # 予測器で更新を近似し、画像のクラススコアを返す。
    def forward(self, images):
        return self.logits(self.run_codes(images, self.predictors))


# 教師モデルの反復履歴から、予測器の入力と学習目標になる符号を集める。
@torch.no_grad()
def gather_traces(model, loader, device):
    samples = {name: [] for name in model.predictors}
    for images, _ in loader:
        features = images.to(device, memory_format=torch.channels_last)
        for number, layer in enumerate(model.model.feature_extractor.layers, start=1):
            name = str(number)
            trace = [] if name in samples else None
            features, _ = layer(features, return_reconstruction=False, trace=trace)
            if trace is not None:
                index = len(trace) - 2 - model.skipped_updates
                current = trace[index]
                previous = trace[index - 1] if index else torch.zeros_like(current)
                samples[name].append((previous.cpu(), current.cpu(), trace[-2].cpu()))
    return samples


# 教師の符号を再現するように 予測器を学習する。
def fit(predictor, samples, epochs, device, *, learning_rate, seed, skipped_updates, layer):
    parameters = predictor.parameters()
    scale = sum(target.square().mean().item() for _, _, target in samples) / len(samples)
    predictor.code_scale.fill_(max(scale ** 0.5, 0.001))
    if isinstance(predictor, SpikingUpdate):
        previous, current, _ = samples[0]
        predictor.initialize_firing_threshold(
            previous.to(device, memory_format=torch.channels_last),
            current.to(device, memory_format=torch.channels_last),
        )
        threshold = predictor.log_firing_threshold
        parameters = [
            {"params": [parameter for parameter in parameters if parameter is not threshold and parameter is not predictor.decay_logit]},
            {"params": [threshold, predictor.decay_logit], "weight_decay": 0.0},
        ]
        print(f"Layer {layer} initial SNN firing threshold: {predictor.firing_threshold.item():.6g}")
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    if skipped_updates == 2:
        cross = sum((current * target).sum(dim=(0, 2, 3))
                    for _, current, target in samples)
        energy = sum(current.square().sum(dim=(0, 2, 3)) for _, current, _ in samples)
        with torch.no_grad():
            gain = cross / energy.clamp_min(1e-8)
            predictor.scale.copy_((gain - 1.0).reshape(1, -1, 1, 1))
    shuffle = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        losses = []
        for index in torch.randperm(len(samples), generator=shuffle).tolist():
            previous, current, target = (x.to(device, memory_format=torch.channels_last) for x in samples[index])
            optimizer.zero_grad(set_to_none=True)
            predicted = predictor(previous, current)
            loss = F.mse_loss(predicted / predictor.code_scale, target / predictor.code_scale)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Layer {layer} predictor epoch {epoch + 1}/{epochs}: scaled MSE {sum(losses)/len(losses):.5f}")
    if isinstance(predictor, SpikingUpdate):
        print(f"Layer {layer} learned SNN firing threshold: {predictor.firing_threshold.item():.6g}")


# CUDA の処理が終わるまで待ち、計測時刻をそろえる。
def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# 元の LISTA と予測器による近似の予測・推論時間を測り、必要に応じて符号誤差も比較する。
@torch.inference_mode()
def benchmark(model, loader, device, *, convergence=False, progress=False):
    model.eval()
    first_images, _ = next(iter(loader))
    first_images = first_images.to(device, memory_format=torch.channels_last)
    model(first_images)
    model.logits(model.run_codes(first_images))
    results = {"original": [], "fast": [], "short": [], "extrapolation": []}
    times = {"original": 0.0, "fast": 0.0}
    labels = []
    errors = {"short": [], "fast": [], "extrapolation": []}

    # 指定した処理を実行し、実行時間を集計する。
    def timed(name, operation):
        synchronize(device)
        start = perf_counter()
        result = operation()
        synchronize(device)
        times[name] += perf_counter() - start
        return result

    for index, (images, target) in enumerate(loader):
        images = images.to(device, memory_format=torch.channels_last)
        operations = {
            "original": lambda: model.run_codes(images),
            "fast": lambda: model.run_codes(images, model.predictors),
        }
        order = ("original", "fast") if index % 2 == 0 else ("fast", "original")
        codes = {}
        logits = {}
        for name in order:
            # 計測対象の最終符号とクラススコアを求める。
            def forward():
                code = operations[name]()
                return code, model.logits(code)
            codes[name], logits[name] = timed(name, forward)
        original, fast = logits["original"], logits["fast"]
        results["original"].append(original.argmax(1).cpu())
        results["fast"].append(fast.argmax(1).cpu())
        labels.append(target)
        if convergence:
            shortcuts = {
                "short": lambda prev, curr: curr,
                "extrapolation": lambda prev, curr: (curr + model.skipped_updates * (curr - prev)).relu(),
            }
            for name, shortcut in shortcuts.items():
                codes[name] = model.run_codes(images, dict.fromkeys(model.predictors, shortcut))
                results[name].append(model.logits(codes[name]).argmax(1).cpu())
            reference = codes["original"]
            norm = reference.flatten(1).norm(dim=1).clamp_min(1e-8)
            for name in errors:
                errors[name].append((codes[name] - reference).flatten(1).norm(dim=1).div(norm).cpu())
        if progress and (index + 1) % 64 == 0:
            print(f"Evaluated {(index + 1) * loader.batch_size}/{len(loader.dataset)} images")
    return ({name: torch.cat(values) for name, values in results.items() if values},
            torch.cat(labels), times,
            {name: torch.cat(values).mean().item() for name, values in errors.items() if values})


# 重複しない評価結果とモデル重みの保存先を予約する。
def reserve_output_paths(metrics_dir, weights_dir, predictor_type="snn"):
    metrics_dir.mkdir(parents=True, exist_ok=True)
    used = []
    weight_stem = f"{predictor_type}_update"
    for directory, pattern in ((metrics_dir, r"metrics([0-9]*)[.](json|pending)"),
                               (weights_dir, rf"{weight_stem}([0-9]*)[.]pth")):
        if directory.is_dir():
            for path in directory.iterdir():
                match = re.fullmatch(pattern, path.name)
                if match:
                    used.append(int(match.group(1) or 1))
    for number in count(max(used, default=0) + 1):
        suffix = "" if number == 1 else str(number)
        metrics_path = metrics_dir / f"metrics{suffix}.json"
        weights_path = weights_dir / f"{weight_stem}{suffix}.pth"
        reservation = metrics_path.with_suffix(".pending")
        try:
            reservation.touch(exist_ok=False)
        except FileExistsError:
            continue
        if not metrics_path.exists() and not weights_path.exists():
            return metrics_path, weights_path, reservation
        reservation.unlink()


# 設定に従って予測器を学習または読み込み、評価結果を保存する。
def main():
    common = json.loads((CONFIG_DIR / "model_config.json").read_text(encoding="utf-8"))
    training_config = json.loads((CONFIG_DIR / "snn_training_config.json").read_text(encoding="utf-8"))
    evaluation = json.loads((CONFIG_DIR / "evaluation_config.json").read_text(encoding="utf-8"))
    seed = common["seed"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save results and newly trained weights to a custom directory")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a trained predictor without refitting it")
    parser.add_argument("--fit-images", type=int, default=training_config["fit_images"])
    parser.add_argument("--test-images", type=int, default=evaluation["test_images"])
    parser.add_argument("--skipped-updates", type=int, choices=(1, 2), default=common["skipped_updates"])
    parser.add_argument("--approximate-layers", nargs="+", type=int, metavar="LAYER")
    parser.add_argument("--skip-ablation", action=argparse.BooleanOptionalAction, default=evaluation["skip_ablation"])
    parser.add_argument("--epochs", type=int, default=training_config["epochs"])
    parser.add_argument("--threads", type=int, default=common["threads"])
    args = parser.parse_args()
    predictor_type = common.get("predictor_type", "snn")
    if not isinstance(predictor_type, str) or predictor_type not in PREDICTOR_TYPES:
        parser.error('predictor_type in model_config.json must be "snn" or "relu"')
    if min(args.fit_images, args.test_images, args.epochs, args.threads) < 1:
        parser.error("Image, epoch and thread counts must be positive")
    if args.skipped_updates not in (1, 2):
        parser.error("skipped_updates must be 1 or 2")
    if min(training_config["batch_size"], evaluation["batch_size"]) < 1:
        parser.error("Batch sizes must be positive")
    if not training_config["learning_rate"] > 0:
        parser.error("Learning rate must be positive")
    if common["target_dataset"] != "CIFAR10":
        parser.error("This accelerator supports CIFAR10")
    torch.set_num_threads(args.threads)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = ROOT / common["teacher_directory"]
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    info = json.loads((DATA_DIR / "datasets_info.json").read_text(encoding="utf-8"))["CIFAR10"]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(info["data_mean"], info["data_std"])])
    training = datasets.CIFAR10(DATA_DIR, train=True, transform=transform)
    test = datasets.CIFAR10(DATA_DIR, train=False, transform=transform)
    if args.fit_images > len(training) or args.test_images > len(test):
        parser.error("Selection exceeds the official split size")
    generator = torch.Generator().manual_seed(seed)
    train_ids = torch.randperm(len(training), generator=generator).tolist()
    test_ids = torch.randperm(len(test), generator=generator).tolist()[:args.test_images]
    fit_loader = DataLoader(Subset(training, train_ids[:args.fit_images]), batch_size=training_config["batch_size"])
    test_loader = DataLoader(Subset(test, test_ids), batch_size=evaluation["batch_size"])
    teacher = ML_CSC_Image_Classification(
        info["input_channels"], info["num_classes"], config["layer_specs"], method=config["method"]
    )
    teacher.load_state_dict(torch.load(base / "model.pth", map_location="cpu", weights_only=True))
    teacher_hash = hashlib.sha256((base / "model.pth").read_bytes()).hexdigest()
    layers = teacher.feature_extractor.layers
    weights = None
    if args.checkpoint:
        weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        saved_type = weights.get("predictor_type", "snn")
        if saved_type != predictor_type:
            parser.error(f"Checkpoint predictor type is {saved_type!r}, but model_config.json selects {predictor_type!r}")
        if weights["teacher_sha256"] != teacher_hash:
            parser.error("The accelerator was trained with different LISTA weights")
        if weights.get("skipped_updates", 1) != args.skipped_updates:
            parser.error("The accelerator checkpoint uses a different skipped-update count")
        saved_layers = tuple(weights.get("approximate_layers", [len(layers)]))
        if args.approximate_layers is not None and tuple(sorted(args.approximate_layers)) != saved_layers:
            parser.error("The requested layers do not match the checkpoint")
        approximate_layers = saved_layers
    else:
        approximate_layers = tuple(sorted(args.approximate_layers or common.get("approximate_layers", [len(layers)])))
    if (not approximate_layers or len(set(approximate_layers)) != len(approximate_layers)
            or any(not 1 <= number <= len(layers) for number in approximate_layers)):
        parser.error("Approximate layers must be distinct, valid 1-based layer numbers")
    if any(args.skipped_updates > layers[number - 1].T - 2 for number in approximate_layers):
        parser.error("Each approximated layer needs at least one exact update before and after the shortcut")
    model = AcceleratedLISTA(teacher, args.skipped_updates, approximate_layers, predictor_type).to(
        device=device, memory_format=torch.channels_last
    )
    model.eval()
    probe, _ = next(iter(fit_loader))
    probe = probe.to(device, memory_format=torch.channels_last)
    with torch.inference_mode():
        torch.testing.assert_close(model.logits(model.run_codes(probe)), teacher(probe, return_reconstructions=False)[0])
    if weights is not None:
        if "predictors" in weights:
            model.predictors.load_state_dict(weights["predictors"])
        else:
            model.predictors[str(len(layers))].load_state_dict(weights["predictor"])
    else:
        print(f"Collecting {args.fit_images} frozen LISTA traces for the {predictor_type} predictor on {device}")
        samples = gather_traces(model, fit_loader, device)
        for layer, predictor in model.predictors.items():
            fit(predictor, samples.pop(layer), args.epochs, device,
                learning_rate=training_config["learning_rate"], seed=seed,
                skipped_updates=args.skipped_updates, layer=layer)
    report = {"predictor_type": predictor_type, "teacher_sha256": teacher_hash,
              "device": device.type, "threads": args.threads, "seed": seed,
              "fit_images": args.fit_images,
              "test_images": args.test_images, "epochs": args.epochs,
              "test_batch_size": evaluation["batch_size"],
              "original_updates": sum(layer.T for layer in teacher.feature_extractor.layers),
              "approximate_layers": list(approximate_layers),
              "skipped_updates_per_layer": args.skipped_updates,
              "fast_updates": sum(layer.T for layer in layers) - args.skipped_updates * len(approximate_layers)}
    if predictor_type == "snn":
        report["snn_membrane_decay"] = {
            layer: predictor.membrane_decay.item() for layer, predictor in model.predictors.items()
        }
        report["snn_firing_thresholds"] = {
            layer: predictor.firing_threshold.item() for layer, predictor in model.predictors.items()
        }
    metrics_dir = args.output or ROOT / "result" / "json"
    weights_dir = args.output or ROOT / "models" / {"snn": "SNN", "relu": "ReLU"}[predictor_type]
    metrics_path, weights_path, reservation = reserve_output_paths(metrics_dir, weights_dir, predictor_type)
    if args.checkpoint is None:
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        with weights_path.open("xb") as checkpoint:
            torch.save({"predictor_type": predictor_type,
                        "predictors": model.predictors.state_dict(),
                        "approximate_layers": list(approximate_layers),
                        "teacher_sha256": teacher_hash, "skipped_updates": args.skipped_updates}, checkpoint)
        print(f"Saved {predictor_type} weights: {weights_path}")
    report["predictor_checkpoint"] = str((args.checkpoint or weights_path).resolve())
    if predictor_type == "snn":
        report["snn_checkpoint"] = report["predictor_checkpoint"]
    print(f"Benchmarking {args.test_images} test images")
    preds, labels, times, errors = benchmark(
        model, test_loader, device, convergence=not args.skip_ablation, progress=True
    )
    delta = (preds["fast"] == labels).float() - (preds["original"] == labels).float()
    mean_delta = delta.mean().item()
    half_width = 1.96 * delta.std(unbiased=len(delta) > 1).item() / len(delta) ** 0.5
    report["fast_accuracy_delta"] = mean_delta
    report["fast_accuracy_delta_approx_95_ci"] = [mean_delta - half_width, mean_delta + half_width]
    report["accuracy"] = {name: (values == labels).float().mean().item() for name, values in preds.items()}
    report["forward_seconds"] = times
    report["fast_speedup"] = times["original"] / times["fast"]
    report["relative_code_l2_error"] = errors
    metrics_json = json.dumps(report, indent=2, allow_nan=False)
    with metrics_path.open("x", encoding="utf-8") as metrics_file:
        metrics_file.write(metrics_json + "\n")
    reservation.unlink()
    print(metrics_json)
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
