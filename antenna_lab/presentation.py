import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from .experiment import OUT, ANGLES, FINE_ANGLES, SEEDS, control_geometry, db, example_features, geometry_metrics, hemisphere, infer, load_data, load_model, power_numpy, random_starts, save_json, write_rows
plt.rcParams.update({
    'figure.dpi': 110,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'font.size': 10,
    'figure.constrained_layout.use': True,
})

def finish(name):
    (OUT / 'figures').mkdir(exist_ok=True)
    plt.savefig(OUT / 'figures' / f'{name}.png', dpi=140)
    plt.show()
    plt.close()

def show_geometry_and_cuts(target, predicted=None, initial=None, name='example', title='Пример'):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    if initial is not None:
        axes[0].scatter(
            initial[:, 0],
            initial[:, 1],
            marker='x',
            color='gray',
            alpha=0.5,
            label='Начальные',
        )
    axes[0].scatter(
        target[:, 0],
        target[:, 1],
        facecolors='none',
        edgecolors='C0',
        s=65,
        label='Целевые',
    )
    if predicted is not None:
        axes[0].scatter(
            predicted[:, 0],
            predicted[:, 1],
            marker='+',
            color='C1',
            s=60,
            label='Предсказание',
        )
    axes[0].set(xlabel='x / λ', ylabel='y / λ', xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect='equal')
    axes[0].legend(fontsize=8)
    for axis, label in enumerate(['XZ', 'YZ']):
        ax = axes[axis + 1]
        ax.plot(FINE_ANGLES, db(power_numpy(target, FINE_ANGLES)[axis]), label='Цель')
        if predicted is not None:
            ax.plot(
                FINE_ANGLES,
                db(power_numpy(predicted, FINE_ANGLES)[axis]),
                label='Модель',
                alpha=0.85,
            )
        ax.axhline(-3, color='gray', ls=':', label='−3 дБ')
        ax.axhline(-10, color='gray', ls='--', label='−10 дБ')
        ax.axvspan(-5, 5, color='C2', alpha=0.08)
        ax.set(
            xlabel='θ, градусы',
            ylabel='Мощность относительно 0°, дБ',
            title=f'Сечение {label}',
            ylim=(-40, 1),
            xlim=(-90, 90),
        )
        ax.legend(fontsize=8)
    fig.suptitle(title)
    finish(name)

def show_dataset(data):
    rows = []
    for label, key in [('Обучение', 'train'), ('Валидация', 'val'), ('Тест', 'test')]:
        ids = data[key]
        coarse = (data['widths'][ids] <= 10).all(1) & (data['psll'][ids] <= -10).all(1)
        rows.append(dict(
            Выборка=label,
            Геометрий=len(ids),
            Приблизительно_допустимых=int(coarse.sum()),
        ))
    display(pd.DataFrame(rows))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    for j in range(2):
        axes[0].hist(data['widths'][:, j], bins=35, alpha=0.5, label=['XZ', 'YZ'][j])
        axes[1].hist(data['psll'][:, j], bins=35, alpha=0.5, label=['XZ', 'YZ'][j])
    axes[0].axvline(10, color='gray', ls='--')
    axes[1].axvline(-10, color='gray', ls='--')
    axes[0].set(xlabel='HPBW, °', ylabel='Количество', title='Ширина целевых лучей')
    axes[1].set(xlabel='PSLL, дБ', ylabel='Количество', title='Боковые лепестки целей')
    axes[0].legend()
    axes[1].legend()
    ids = data['train'][:30]
    axes[2].plot(ANGLES, db(data['power'][ids, 0]).T, alpha=0.18)
    axes[2].set(xlabel='θ, °', ylabel='Мощность, дБ', ylim=(-40, 1), title='30 целевых сечений XZ')
    finish('dataset_distributions')

def histories(methods):
    fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), 3.7), squeeze=False)
    for ax, method in zip(axes[0], methods):
        seeds = SEEDS
        if method == 'physics_scratch':
            seeds = [42]
        for seed in seeds:
            frame = pd.read_csv(OUT / 'history' / f'{method}_seed{seed}.csv')
            ax.plot(frame.epoch, frame.val_loss, label=f'validation, seed {seed}')
            if seed == 42:
                ax.plot(frame.epoch, frame.train_loss, ls='--', alpha=0.6, label='train, seed 42')
        ax.set(
            xlabel='Эпоха',
            ylabel='Ошибка (шкалы методов различаются)',
            title=method,
            yscale='log',
        )
        ax.legend(fontsize=8)
    finish('history_' + '_'.join(methods))

def loss_components():
    frame = pd.read_csv(OUT / 'history' / 'physics_finetune_seed42.csv')
    fig, ax = plt.subplots(figsize=(8, 4))
    for col in ['pattern', 'side', 'width', 'separation']:
        ax.plot(frame.epoch, np.maximum(frame[col], 1e-12), label=col)
    ax.set(
        xlabel='Эпоха',
        ylabel='Составляющая до умножения на вес',
        yscale='log',
        title='Из чего складывается физическая ошибка, seed 42',
    )
    ax.legend()
    finish('physics_components')

def collect_metrics(methods):
    frames = []
    for method in methods:
        if method in ['direct_adam', 'fixed_control']:
            path = OUT / 'metrics' / f'{method}.csv'
            frames.append(pd.read_csv(path))
        else:
            seeds = SEEDS
            if method == 'physics_scratch':
                seeds = [42]
            for seed in seeds:
                path = OUT / 'metrics' / f'{method}_seed{seed}.csv'
                frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)

def result_tables(methods):
    frame = collect_metrics(methods)
    rows = []
    for (method, seed), group in frame.groupby(['method', 'seed'], sort=False):
        valid = group[group.target_passed]
        eligible_rate = None
        if len(valid) > 0:
            eligible_rate = 100 * valid.passed.mean()
        rows.append(dict(
            method=method,
            seed=seed,
            cases=len(group),
            eligible_targets=len(valid),
            passed_all_pct=100 * group.passed.mean(),
            passed_eligible_pct=eligible_rate,
            median_max_hpbw_deg=group[['x_hpbw_deg', 'y_hpbw_deg']].max(axis=1).median(),
            median_worst_psll_db=group[['x_psll_db', 'y_psll_db']].max(axis=1).median(),
            min_distance_lambda=group.min_distance_lambda.min(),
            mean_pattern_mse_eligible=valid.pattern_mse.mean(),
            mean_pattern_mse=group.pattern_mse.mean(),
        ))
    summary = pd.DataFrame(rows)
    display(summary.style.format(
        precision=5,
        formatter={'mean_pattern_mse': '{:.3e}', 'mean_pattern_mse_eligible': '{:.3e}'},
    ))
    summary.to_csv(OUT / ('summary_' + '_'.join(methods) + '.csv'), index=False)
    return (frame, summary)

def comparison_plots(frame):
    methods = []
    for method in frame.method.unique():
        if method != 'direct_adam':
            methods.append(method)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, method in enumerate(methods):
        group = frame[(frame.method == method) & frame.target_passed]
        axes[0].bar(i, 100 * group.passed.mean())
        widths = group[['x_hpbw_deg', 'y_hpbw_deg']].max(axis=1).to_numpy()
        sides = group[['x_psll_db', 'y_psll_db']].max(axis=1).to_numpy()
        axes[1].scatter(np.full(len(widths), i), widths, s=3, alpha=0.1)
        axes[1].plot(i, np.nanmedian(widths), marker='_', color='black', ms=20)
        axes[2].scatter(np.full(len(sides), i), sides, s=3, alpha=0.1)
        axes[2].plot(i, np.nanmedian(sides), marker='_', color='black', ms=20)
    for ax in axes:
        ax.set_xticks(range(len(methods)), methods, rotation=20, ha='right')
    axes[0].set(ylabel='Выполнены все условия, %', ylim=(0, 105), title='Только допустимые цели')
    axes[1].set(ylabel='Худшая HPBW двух сечений, °')
    axes[1].axhline(10, ls='--', color='gray')
    axes[2].set(ylabel='Худший PSLL двух сечений, дБ')
    axes[2].axhline(-10, ls='--', color='gray')
    finish('method_comparison')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, eligible_only in zip(axes, [False, True]):
        groups = []
        for method in methods:
            part = frame[frame.method == method]
            if eligible_only:
                part = part[part.target_passed]
            groups.append(np.maximum(part.pattern_mse.to_numpy(), 1e-12))
        title = 'Все целевые диаграммы'
        if eligible_only:
            title = 'Только допустимые цели'
        ax.boxplot(groups, tick_labels=methods, showfliers=False)
        ax.set(yscale='log', ylabel='MSE линейной мощности (меньше — лучше)', title=title)
        ax.tick_params(axis='x', labelrotation=25)
    finish('pattern_error_comparison')

def control_inference(methods=('mlp',), seed=42):
    target = control_geometry()
    initial = random_starts(1, seed=12345)[0]
    features = example_features(target, initial)
    results = {'target': geometry_metrics(target)}
    rows = []
    for method in methods:
        model, _ = load_model(method, seed)
        predicted = infer(model, features)[0]
        results[method] = geometry_metrics(predicted)
        show_geometry_and_cuts(
            target,
            predicted,
            initial,
            name=f'control_{method}',
            title=f'Контрольная цель; {method}, seed {seed}',
        )
        for n, (x, y) in enumerate(predicted):
            rows.append(dict(method=method, element=n + 1, x_lambda=float(x), y_lambda=float(y)))
    write_rows(OUT / 'coordinates' / 'control_predictions.csv', rows)
    save_json(OUT / 'control_results.json', results)
    metric_rows = []
    for method, result in results.items():
        row = {'method': method, 'passed': result['passed'],
               'HPBW_X': result['x']['hpbw_deg'], 'HPBW_Y': result['y']['hpbw_deg'],
               'PSLL_X': result['x']['psll_db'], 'PSLL_Y': result['y']['psll_db'],
               'd_min': result['min_distance_lambda']}
        metric_rows.append(row)
    display(pd.DataFrame(metric_rows).round(4))
    return results

def test_examples(method='mlp', seed=42):
    data = load_data()
    model, _ = load_model(method, seed)
    for position in [0, 1, 2]:
        i = data['test'][position]
        predicted = infer(model, data['features'][i:i + 1])[0]
        show_geometry_and_cuts(
            data['coords'][i],
            predicted,
            data['starts'][i],
            name=f'test_{position}_{method}',
            title=f'Тест #{position}, sample {i}; {method}',
        )

def control_main_lobe_comparison():
    target = control_geometry()
    initial = random_starts(1, 12345)[0]
    features = example_features(target, initial)
    variants = {'Цель': target}
    for method in ['mlp', 'physics_finetune', 'physics_scratch']:
        model, record = load_model(method, 42)
        variants[method] = infer(model, features)[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis in range(2):
        ax = axes[axis]
        for label, coords in variants.items():
            line_style = '-'
            if label == 'Цель':
                line_style = '--'
            power = power_numpy(coords, FINE_ANGLES)[axis]
            ax.plot(FINE_ANGLES, db(power), label=label, ls=line_style, alpha=0.85)
        ax.axhline(10 * np.log10(0.5), color='gray', ls=':')
        ax.axvline(-5, color='gray', ls=':')
        ax.axvline(5, color='gray', ls=':')
        titles = ['XZ: главный лепесток', 'YZ: главный лепесток']
        ax.set(
            xlim=(-8, 8),
            ylim=(-6, 0.2),
            xlabel='θ, °',
            ylabel='Мощность, дБ',
            title=titles[axis],
        )
        ax.legend(fontsize=8)
    finish('control_main_lobe_zoom')

def spatial_diagnostics(methods=('mlp', 'physics_finetune', 'physics_scratch')):
    data = load_data()
    reference = pd.read_csv(OUT / 'metrics' / 'mlp_seed42.csv')
    ids = reference.loc[reference.target_passed, 'sample_id'].to_numpy()[:20]
    cases = [('control', control_geometry(), random_starts(1, 12345)[0])]
    for sample_id in ids:
        cases.append((str(sample_id), data['coords'][sample_id], data['starts'][sample_id]))
    models = {}
    for method in methods:
        model, record = load_model(method, 42)
        models[method] = model
    rows = []
    for sample, target, initial in cases:
        variants = {'target': target}
        features = example_features(target, initial)
        for method, model in models.items():
            variants[method] = infer(model, features)[0]
        target_metrics = geometry_metrics(target)
        cone = min(target_metrics['x']['first_min_deg'], target_metrics['y']['first_min_deg'])
        for method, coords in variants.items():
            theta, phi, p = hemisphere(coords)
            mask = theta >= cone
            excluded = p[mask]
            index = np.unravel_index(np.argmax(excluded), excluded.shape)
            row = dict(
                sample=sample,
                method=method,
                excluded_cone_deg=cone,
                peak_outside_cone_db=float(db(excluded.max())),
                theta_deg=float(theta[mask][index[0]]),
                phi_deg=float(phi[index[1]]),
            )
            rows.append(row)
            if sample == 'control':
                fig, ax = plt.subplots(figsize=(8, 4))
                image = ax.pcolormesh(
                    phi,
                    theta,
                    db(p, floor=-40),
                    vmin=-40,
                    vmax=0,
                    shading='auto',
                    cmap='viridis',
                )
                ax.axhline(cone, color='white', ls='--', lw=1)
                ax.set(
                    xlabel='Азимут α, °',
                    ylabel='Отклонение от нормали θ, °',
                    title=f'Передняя полусфера: {method}',
                )
                fig.colorbar(image, ax=ax, label='Мощность относительно 0°, дБ')
                finish(f'hemisphere_control_{method}')
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'metrics' / 'hemisphere_diagnostics.csv', index=False)
    display(frame.groupby('method').peak_outside_cone_db.agg(['min', 'median', 'max']).round(3))
    return frame

def matched_direct_table(frame):
    direct_ids = frame.loc[frame.method == 'direct_adam', 'sample_id'].unique()
    matched = frame[frame.sample_id.isin(direct_ids)]
    rows = []
    for method, group in matched.groupby('method'):
        rows.append({
            'method': method,
            'cases': len(group),
            'passed_pct': 100 * group.passed.mean(),
            'pattern_mse': group.pattern_mse.mean(),
        })
    table = pd.DataFrame(rows).set_index('method')
    display(table)
    table.to_csv(OUT / 'matched_first50.csv')
    timing = []
    for method in ['mlp', 'physics_finetune', 'physics_scratch', 'direct_adam']:
        name = f'{method}_seed42.timing.json'
        kind = 'single inference'
        if method == 'direct_adam':
            name = 'direct_adam.timing.json'
            kind = 'batched search / case'
        values = json.loads((OUT / 'metrics' / name).read_text())
        if method == 'direct_adam':
            seconds = values['amortized_seconds_per_case']
        else:
            seconds = values['single_seconds_per_case']
        timing.append({'method': method, 'seconds_per_case': seconds, 'timing_kind': kind})
    display(pd.DataFrame(timing))
