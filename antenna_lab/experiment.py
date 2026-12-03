import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from scipy.signal import find_peaks
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
ANGLES = np.arange(-90.0, 91.0)
FINE_ANGLES = np.linspace(-90, 90, 3601)
SEEDS = (42, 43, 44)
CONFIG = dict(
    n_elements=16,
    field_half_size=3.0,
    min_separation=0.5,
    n_samples=6000,
    split_seed=20261203,
    seeds=list(SEEDS),
    amplitude=1.0,
    phase=0.0,
    width_limit_deg=10.0,
    psll_limit_db=-10.0,
    training_angle_step_deg=1.0,
    evaluation_angle_step_deg=0.05,
    model='isotropic_far_field',
    validation_scope='two_principal_cuts',
    torch_threads=2,
)

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(CONFIG['torch_threads'])
    torch.use_deterministic_algorithms(True)

def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
        encoding='utf-8',
    )

def power_numpy(coords, angles=ANGLES):
    coords = np.asarray(coords, dtype=np.float64)
    batch_shape = coords.shape[:-2]
    n_elements = coords.shape[-2]
    points = coords.reshape(-1, n_elements, 2)
    sines = np.sin(np.deg2rad(angles)).reshape(1, -1, 1)
    cuts = []
    for axis in range(2):
        positions = points[:, :, axis].reshape(-1, 1, n_elements)
        phases = 2 * np.pi * positions * sines
        fields = np.exp(1j * phases)
        field = fields.mean(axis=2)
        cuts.append(np.abs(field) ** 2)
    result = np.stack(cuts, axis=1)
    return result.reshape(batch_shape + (2, len(angles)))

def power_torch(coords, angles=None):
    if angles is None:
        angles = torch.as_tensor(ANGLES, dtype=coords.dtype, device=coords.device)
    batch_shape = coords.shape[:-2]
    n_elements = coords.shape[-2]
    points = coords.reshape(-1, n_elements, 2)
    sines = torch.sin(torch.deg2rad(angles)).reshape(1, -1, 1)
    cuts = []
    for axis in range(2):
        positions = points[:, :, axis].reshape(-1, 1, n_elements)
        phases = 2 * math.pi * positions * sines
        real = torch.cos(phases).mean(dim=2)
        imag = torch.sin(phases).mean(dim=2)
        cuts.append(real.square() + imag.square())
    result = torch.stack(cuts, dim=1)
    return result.reshape(batch_shape + (2, len(angles)))

def db(power, floor=-60):
    return 10 * np.log10(np.maximum(power, 10 ** (floor / 10)))

def min_distance(coords):
    coords = np.asarray(coords)
    batch_shape = coords.shape[:-2]
    first = coords.reshape(-1, 16, 1, 2)
    second = coords.reshape(-1, 1, 16, 2)
    distances = np.linalg.norm(first - second, axis=3)
    for element in range(16):
        distances[:, element, element] = np.inf
    result = distances.min(axis=(1, 2))
    return result.reshape(batch_shape)

def cut_metrics(p, angles=FINE_ANGLES):
    p = np.asarray(p)
    center = int(np.argmin(abs(angles)))
    result = dict(
        hpbw_deg=None,
        psll_db=None,
        first_min_deg=None,
        peak_deg=float(angles[np.argmax(p)]),
        valid=False,
    )
    crossings = np.flatnonzero(p[center:] <= 0.5)
    left_crossings = np.flatnonzero(p[:center] <= 0.5)
    minima = find_peaks(-p)[0]
    left_min = minima[minima < center]
    right_min = minima[minima > center]
    if not (len(crossings) and len(left_crossings) and len(left_min) and len(right_min)):
        return result
    r = center + crossings[0]
    l = left_crossings[-1]
    right = np.interp(0.5, [p[r], p[r - 1]], [angles[r], angles[r - 1]])
    left = np.interp(0.5, [p[l], p[l + 1]], [angles[l], angles[l + 1]])
    lm, rm = (left_min[-1], right_min[0])
    side_max = max(p[:lm + 1].max(), p[rm:].max())
    result.update(
        hpbw_deg=float(right - left),
        psll_db=float(10 * np.log10(max(side_max, 1e-12))),
        first_min_deg=float(min(abs(angles[lm]), abs(angles[rm]))),
        valid=True,
    )
    return result

def geometry_metrics(coords):
    power = power_numpy(coords, FINE_ANGLES)
    cut_x = cut_metrics(power[0])
    cut_y = cut_metrics(power[1])
    distance = float(min_distance(coords))
    within_field = bool(np.max(np.abs(coords)) <= 3.0 + 1e-07)
    passed = within_field and distance >= 0.5 - 1e-07
    for cut in [cut_x, cut_y]:
        if not cut['valid']:
            passed = False
        elif cut['hpbw_deg'] > 10 or cut['psll_db'] > -10:
            passed = False
        elif abs(cut['peak_deg']) > 0.05:
            passed = False
    return {
        'x': cut_x,
        'y': cut_y,
        'min_distance_lambda': distance,
        'within_field': within_field,
        'passed': bool(passed),
    }

def fixed_permutation():
    rng = np.random.default_rng(42)
    for _ in range(10000):
        p = rng.permutation(16)
        if np.all(np.abs(np.diff(p)) >= 2):
            return p
    raise RuntimeError('Cannot find the canonical pairing')

def control_geometry():
    axis = (np.arange(16) - 7.5) * 0.35
    return np.stack([axis, axis[fixed_permutation()]], axis=-1)

def random_starts(n, seed=804):
    rng = np.random.default_rng(seed)
    arrays = []
    for sample in range(n):
        points = []
        for attempt in range(20000):
            point = rng.uniform(-3, 3, 2)
            if len(points) == 0:
                points.append(point)
            else:
                distances = np.linalg.norm(np.asarray(points) - point, axis=1)
                if distances.min() >= 0.5:
                    points.append(point)
            if len(points) == 16:
                break
        if len(points) != 16:
            raise RuntimeError('Не удалось разместить 16 элементов')
        arrays.append(points)
    return np.asarray(arrays, dtype=np.float32)

def prepare_data(force=False):
    path = OUT / 'dataset.npz'
    if path.exists() and (not force):
        return load_data()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(CONFIG['split_seed'])
    n = CONFIG['n_samples']
    base = rng.uniform(0.275, 0.38, (n, 2, 1))
    noise = rng.normal(0, 0.018, (n, 2, 8))
    half_gaps = np.clip(base + noise, 0.26, 0.39)
    mirrored_gaps = np.flip(half_gaps[:, :, :7], axis=2)
    gaps = np.concatenate([half_gaps, mirrored_gaps], axis=2)
    axes = np.concatenate([np.zeros((n, 2, 1)), np.cumsum(gaps, axis=2)], axis=2)
    axes = axes - axes.mean(axis=2, keepdims=True)
    perm = fixed_permutation()
    x_coords = axes[:, 0, :]
    y_coords = axes[:, 1, :][:, perm]
    coords = np.stack([x_coords, y_coords], axis=2).astype(np.float32)
    starts = random_starts(n)
    power_parts = []
    for part in np.array_split(coords, 60):
        power_parts.append(power_numpy(part))
    power = np.concatenate(power_parts).astype(np.float32)
    pattern_features = np.maximum(db(power), -40).reshape(n, -1) / 40
    start_features = starts.reshape(n, -1) / 3
    features = np.concatenate([pattern_features, start_features], axis=1).astype(np.float32)
    order = rng.permutation(n)
    train = order[:4200]
    val = order[4200:5100]
    test = order[5100:]
    widths = np.empty((n, 2), dtype=np.float32)
    psll = np.empty((n, 2), dtype=np.float32)
    nulls = np.empty((n, 2), dtype=np.float32)
    for sample in range(n):
        for cut in range(2):
            metrics = cut_metrics(power[sample, cut], ANGLES)
            widths[sample, cut] = metrics['hpbw_deg']
            psll[sample, cut] = metrics['psll_db']
            nulls[sample, cut] = metrics['first_min_deg']
    np.savez_compressed(
        path,
        coords=coords,
        starts=starts,
        power=power,
        features=features,
        train=train,
        val=val,
        test=test,
        widths=widths,
        psll=psll,
        nulls=nulls,
        angles=ANGLES,
        pairing=perm,
    )
    metadata = CONFIG.copy()
    metadata['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata['pairing'] = perm.tolist()
    metadata['family'] = 'centered symmetric axes, fixed canonical x-y pairing'
    metadata['counts'] = {'train': 4200, 'validation': 900, 'test': 900}
    metadata['feature_order'] = 'cut_x_db/40, cut_y_db/40, initial_xy_flat/3'
    metadata['note'] = 'Coordinate labels canonicalize a restricted family, not arbitrary 2D synthesis.'
    save_json(OUT / 'dataset_metadata.json', metadata)
    print('Датасет сохранён:', n)
    return load_data()

def load_data():
    result = {}
    with np.load(OUT / 'dataset.npz') as data:
        for key in data.files:
            result[key] = data[key]
    return result

class CoordinateMLP(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(394, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
        )

    def forward(self, features):
        return (3 * torch.tanh(self.net(features))).reshape(-1, 16, 2)

def physics_loss(coords, target_power, nulls):
    predicted = power_torch(coords)
    predicted_log = torch.log10(predicted.clamp_min(0.0001)) / 4
    target_log = torch.log10(target_power.clamp_min(0.0001)) / 4
    pattern = (predicted_log - target_log).square().mean()
    angles = torch.as_tensor(ANGLES, dtype=coords.dtype, device=coords.device)
    side_mask = angles.abs().reshape(1, 1, -1) >= nulls.unsqueeze(2)
    side_excess = torch.relu(predicted - 0.1).square()
    side = (side_excess * side_mask).amax(dim=2).mean()
    width = torch.relu(predicted[:, :, [85, 95]] - 0.5).square().mean()
    first = coords.unsqueeze(2)
    second = coords.unsqueeze(1)
    squared_distances = (first - second).square().sum(dim=3)
    pairs = torch.triu_indices(16, 16, 1, device=coords.device)
    distances = torch.sqrt(squared_distances[:, pairs[0], pairs[1]] + 1e-12)
    separation = (torch.relu(0.5 - distances) / 0.5).square().mean()
    total = pattern + 5 * side + 5 * width + 10 * separation
    terms = {'pattern': pattern, 'side': side, 'width': width, 'separation': separation}
    return (total, terms)

def checkpoint_path(method, seed):
    return OUT / 'models' / f'{method}_seed{seed}.pt'

def load_model(method, seed=42):
    model = CoordinateMLP()
    saved = torch.load(checkpoint_path(method, seed), map_location='cpu', weights_only=True)
    current_sha = hashlib.sha256((OUT / 'dataset.npz').read_bytes()).hexdigest()
    if saved['dataset_sha256'] != current_sha:
        raise ValueError('Dataset differs from checkpoint; retrain with force=True')
    model.load_state_dict(saved['state_dict'])
    model.eval()
    return (model, saved)

def copy_weights(model):
    weights = {}
    for name, value in model.state_dict().items():
        weights[name] = value.detach().clone()
    return weights

def training_loss(model, tensors, ids, method):
    predicted = model(tensors['features'][ids])
    if method != 'mlp':
        return physics_loss(predicted, tensors['power'][ids], tensors['nulls'][ids])
    error = (predicted - tensors['coords'][ids]) / 3
    loss = error.square().mean()
    return (loss, {'coordinate_mse': loss})

def validation_loss(model, tensors, ids, method, batch_size):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in ids.split(batch_size):
            loss, terms = training_loss(model, tensors, batch, method)
            total += float(loss) * len(batch)
    return total / len(ids)

def train(method, seed, data=None, force=False, max_epochs=200, patience=25):
    path = checkpoint_path(method, seed)
    if path.exists() and (not force):
        print('Загружена модель:', path.name)
        model, record = load_model(method, seed)
        return record
    if data is None:
        data = load_data()
    seed_all(seed)
    model = CoordinateMLP()
    if method == 'physics_finetune':
        model, record = load_model('mlp', seed)
    if method == 'mlp':
        learning_rate = 0.001
        batch_size = 128
    else:
        learning_rate = 0.0001
        batch_size = 64
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    tensors = {}
    for name in ['features', 'coords', 'power', 'nulls']:
        tensors[name] = torch.from_numpy(data[name])
    train_ids = torch.as_tensor(data['train'])
    val_ids = torch.as_tensor(data['val'])
    path.parent.mkdir(exist_ok=True, parents=True)
    history_path = OUT / 'history' / f'{method}_seed{seed}.csv'
    history_path.parent.mkdir(exist_ok=True)
    start = time.perf_counter()
    best_loss = validation_loss(model, tensors, val_ids, method, batch_size)
    best_epoch = 0
    bad_epochs = 0
    best_state = copy_weights(model)
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        sums = {}
        train_loss = 0.0
        order = torch.randperm(len(train_ids))
        shuffled_ids = train_ids[order]
        for ids in shuffled_ids.split(batch_size):
            optimizer.zero_grad()
            loss, terms = training_loss(model, tensors, ids, method)
            if not torch.isfinite(loss):
                raise RuntimeError('Ошибка обучения не является конечным числом')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += float(loss.detach()) * len(ids)
            for name, value in terms.items():
                if name not in sums:
                    sums[name] = 0.0
                sums[name] += float(value.detach()) * len(ids)
        val_loss = validation_loss(model, tensors, val_ids, method, batch_size)
        row = {
            'epoch': epoch,
            'train_loss': train_loss / len(train_ids),
            'val_loss': val_loss,
            'elapsed_s': time.perf_counter() - start,
        }
        for name, value in sums.items():
            row[name] = value / len(train_ids)
        history.append(row)
        write_rows(history_path, history)
        if val_loss < best_loss - 1e-08:
            best_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
            best_state = copy_weights(model)
        else:
            bad_epochs += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                method,
                seed,
                'эпоха',
                epoch,
                'train',
                row['train_loss'],
                'val',
                val_loss,
                flush=True,
            )
        if bad_epochs >= patience:
            break
    record = {
        'state_dict': best_state,
        'method': method,
        'seed': seed,
        'best_epoch': best_epoch,
        'validation_loss': best_loss,
        'epochs_run': len(history),
        'training_seconds': time.perf_counter() - start,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'architecture': [394, 256, 256, 128, 32],
        'dataset_sha256': hashlib.sha256((OUT / 'dataset.npz').read_bytes()).hexdigest(),
    }
    torch.save(record, path)
    info = record.copy()
    del info['state_dict']
    save_json(path.with_suffix('.json'), info)
    return record

def infer(model, features):
    with torch.no_grad():
        return model(torch.as_tensor(features, dtype=torch.float32)).numpy()

def example_features(coords, starts):
    return features_from_patterns(power_numpy(coords), starts)

def features_from_patterns(target_power, initial_coords):
    p = np.asarray(target_power, dtype=np.float64)
    starts = np.asarray(initial_coords, dtype=np.float64)
    if p.shape != (2, 181) or starts.shape != (16, 2):
        raise ValueError('Expected power (2,181), starts (16,2)')
    if not np.isfinite(p).all() or not np.isfinite(starts).all():
        raise ValueError('Inputs must be finite')
    if (p < 0).any() or (p > 1 + 1e-06).any() or (not np.allclose(p[:, 90], 1)):
        raise ValueError('Power must lie in [0,1] and be normalized to 1 at 0 degrees')
    if np.abs(starts).max() > 3 or min_distance(starts) < 0.5 - 1e-07:
        raise ValueError('Initial geometry violates field or minimum distance')
    return np.concatenate([
        np.maximum(db(p), -40).reshape(-1) / 40,
        starts.reshape(-1) / 3,
    ]).astype(np.float32)[None]

def evaluate_predictions(predicted, targets, starts, sample_ids, method, seed):
    rows = []
    for i, (
        xy,
        target,
        initial,
        sample_id,
    ) in enumerate(zip(predicted, targets, starts, sample_ids)):
        m = geometry_metrics(xy)
        t = geometry_metrics(target)
        row = dict(
            method=method,
            seed=seed,
            sample_id=int(sample_id),
            passed=m['passed'],
            target_passed=t['passed'],
            within_field=m['within_field'],
            min_distance_lambda=m['min_distance_lambda'],
            coordinate_rmse_lambda=float(np.sqrt(np.mean((xy - target) ** 2))),
            movement_rms_lambda=float(np.sqrt(np.mean(np.sum((xy - initial) ** 2, axis=-1)))),
            pattern_mse=float(np.mean((power_numpy(xy) - power_numpy(target)) ** 2)),
        )
        for axis in ('x', 'y'):
            for key in ('hpbw_deg', 'psll_db', 'peak_deg'):
                row[f'{axis}_{key}'] = m[axis][key]
        rows.append(row)
        if (i + 1) % 300 == 0:
            print(f'Evaluated {method}/{seed}: {i + 1}/{len(predicted)}', flush=True)
    return rows

def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def evaluate_model(method, seed, data=None, force=False):
    path = OUT / 'metrics' / f'{method}_seed{seed}.csv'
    if path.exists() and (not force):
        return path
    if data is None:
        data = load_data()
    ids = data['test']
    model, _ = load_model(method, seed)
    features = data['features'][ids]
    infer(model, features[:1])
    timings = []
    for _ in range(5):
        start = time.perf_counter()
        predicted = infer(model, features)
        timings.append((time.perf_counter() - start) / len(ids))
    single = []
    for feature in features[:100]:
        start = time.perf_counter()
        infer(model, feature[None])
        single.append(time.perf_counter() - start)
    save_json(
        path.with_suffix('.timing.json'),
        dict(
            batch_seconds_per_case=float(np.median(timings)),
            single_seconds_per_case=float(np.median(single)),
            note='CPU inference only; dense verification and training excluded',
        ),
    )
    rows = evaluate_predictions(
        predicted,
        data['coords'][ids],
        data['starts'][ids],
        ids,
        method,
        seed,
    )
    write_rows(path, rows)
    np.savez_compressed(
        OUT / 'metrics' / f'{method}_seed{seed}_predictions.npz',
        sample_ids=ids,
        coords=predicted,
    )
    return path

def direct_optimization(data=None, force=False):
    path = OUT / 'metrics' / 'direct_adam.csv'
    if path.exists() and (not force):
        return path
    if data is None:
        data = load_data()
    seed_all(42)
    ids = data['test'][:50]
    initial = np.stack(
        [data['starts'][ids], random_starts(50, 991), random_starts(50, 992)],
        axis=1,
    )
    raw = nn.Parameter(torch.atanh(torch.as_tensor(initial.reshape(-1, 16, 2) / 3).clamp(
        -0.99999,
        0.99999,
    )))
    target = torch.as_tensor(np.repeat(data['power'][ids], 3, axis=0))
    nulls = torch.as_tensor(np.repeat(data['nulls'][ids], 3, axis=0))
    optimizer = torch.optim.Adam([raw], lr=0.03)
    start = time.perf_counter()
    best_coords = 3 * torch.tanh(raw.detach()).clone()

    def individual_loss(xy):
        losses = []
        for index in range(len(xy)):
            loss, terms = physics_loss(
                xy[index:index+1],
                target[index:index+1],
                nulls[index:index+1],
            )
            losses.append(loss)
        return torch.stack(losses)
    with torch.no_grad():
        best_losses = individual_loss(best_coords)
    for step in range(500):
        optimizer.zero_grad()
        xy = 3 * torch.tanh(raw)
        loss = physics_loss(xy, target, nulls)[0]
        loss.backward()
        optimizer.step()
        if step % 25 == 24 or step == 0:
            with torch.no_grad():
                xy = 3 * torch.tanh(raw)
                losses = individual_loss(xy)
                improved = losses < best_losses
                best_coords[improved] = xy[improved]
                best_losses = torch.minimum(losses, best_losses)
        if (step + 1) % 100 == 0:
            print(f'Direct Adam step={step + 1}/500 loss={float(loss.detach()):.5g}', flush=True)
    elapsed = time.perf_counter() - start
    winner = best_losses.reshape(50, 3).argmin(1)
    predicted = best_coords.reshape(50, 3, 16, 2)[torch.arange(50), winner].numpy()
    rows = evaluate_predictions(
        predicted,
        data['coords'][ids],
        data['starts'][ids],
        ids,
        'direct_adam',
        42,
    )
    write_rows(path, rows)
    save_json(
        path.with_suffix('.timing.json'),
        dict(
            total_seconds=elapsed,
            amortized_seconds_per_case=elapsed / 50,
            cases=50,
            starts_per_case=3,
            steps=500,
            note='Batched CPU search incl. best-iterate selection; excludes dense verification',
        ),
    )
    np.savez_compressed(path.with_suffix('.npz'), sample_ids=ids, coords=predicted)
    return path

def evaluate_fixed_control(data=None, force=False):
    path = OUT / 'metrics' / 'fixed_control.csv'
    if path.exists() and (not force):
        return path
    if data is None:
        data = load_data()
    ids = data['test']
    predicted = np.repeat(control_geometry()[None], len(ids), axis=0)
    rows = evaluate_predictions(
        predicted,
        data['coords'][ids],
        data['starts'][ids],
        ids,
        'fixed_control',
        0,
    )
    write_rows(path, rows)
    return path

def hemisphere(coords, step=1.0):
    theta = np.arange(0, 90 + step / 2, step)
    phi = np.arange(0, 360, step)
    theta_grid, phi_grid = np.meshgrid(np.deg2rad(theta), np.deg2rad(phi), indexing='ij')
    u = np.sin(theta_grid) * np.cos(phi_grid)
    v = np.sin(theta_grid) * np.sin(phi_grid)
    directions = np.column_stack([u.ravel(), v.ravel()])
    power_parts = []
    for part in np.array_split(directions, 20):
        phases = 2 * np.pi * (part @ coords.T)
        field = np.exp(1j * phases).mean(axis=1)
        power_parts.append(np.abs(field) ** 2)
    power = np.concatenate(power_parts)
    return (theta, phi, power.reshape(theta_grid.shape))

def verify_physics():
    seed_all(42)
    xy = control_geometry()
    p_np = power_numpy(xy)
    p_torch = power_torch(torch.tensor(xy, dtype=torch.float64)).numpy()
    error = float(np.max(np.abs(p_np - p_torch)))
    assert error < 1e-12
    assert np.allclose(p_np[:, 90], 1)
    assert np.allclose(p_np, p_np[:, ::-1])
    assert np.allclose(power_numpy(xy + [0.7, -0.2]), p_np)
    assert np.allclose(power_numpy(xy[::-1]), p_np)
    assert min_distance(xy) >= 0.5
    control = geometry_metrics(xy)
    assert control['passed']
    assert abs(control['x']['hpbw_deg'] - 9.08876) < 0.002
    assert abs(control['x']['psll_db'] + 13.14683) < 0.005
    regular = np.stack(np.meshgrid(np.arange(4) * 0.5, np.arange(4) * 0.5), axis=-1).reshape(16, 2)
    regular_result = geometry_metrics(regular)
    assert abs(regular_result['x']['hpbw_deg'] - 26.32295) < 0.002
    assert not regular_result['passed']
    grating_result = geometry_metrics((regular - regular.mean(axis=0)) * 3)
    assert grating_result['within_field']
    assert grating_result['x']['hpbw_deg'] < 10
    assert grating_result['x']['psll_db'] > -0.01
    assert not grating_result['passed']
    assert not geometry_metrics(np.zeros((16, 2)))['passed']
    coords = torch.tensor(xy, dtype=torch.float64, requires_grad=True)
    angles = torch.tensor([-27.3, 7.4, 43.1], dtype=torch.float64)
    scalar = power_torch(coords, angles).sum()
    scalar.backward()
    analytical = coords.grad.numpy()
    numerical = np.zeros_like(xy)
    eps = 1e-06
    for i in range(16):
        for j in range(2):
            plus, minus = (xy.copy(), xy.copy())
            plus[i, j] += eps
            minus[i, j] -= eps
            numerical[
                i,
                j,
            ] = (power_numpy(plus, angles.numpy()).sum() - power_numpy(minus, angles.numpy()).sum()) / (2 * eps)
    grad_error = float(np.max(abs(numerical - analytical)))
    assert grad_error < 1e-07
    c = torch.tensor(xy * 0.8, dtype=torch.float64, requires_grad=True)[None]
    target = torch.tensor(p_np, dtype=torch.float64)[None]
    nulls = torch.tensor([[10.0, 10.0]], dtype=torch.float64)
    loss, _ = physics_loss(c, target, nulls)
    gradient = torch.autograd.grad(loss, c)[0]
    assert torch.isfinite(gradient).all()
    result = dict(
        numpy_torch_max_error=error,
        finite_difference_max_error=grad_error,
        control=control,
        regular_4x4=regular_result,
        grating_lobes_4x4=grating_result,
        checks=[
            'boresight',
            'even cuts',
            'translation invariance',
            'element permutation',
            'dense metrics',
            'grating lobes',
            'degenerate array',
            'field gradient',
            'finite training gradient',
        ],
    )
    save_json(OUT / 'physics_checks.json', result)
    return result
