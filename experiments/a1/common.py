"""Phase A1 settings: released `*_t50` config with A1_TASKS (environment, default 100) equal tasks; only the keys below differ."""
import json
import os

RESEARCH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
TASKS = int(os.environ.get('A1_TASKS', 100)); assert 200 % TASKS == 0   # all datasets used here have 200 classes
OVERRIDES = dict(init_cls=200//TASKS, increment=200//TASKS, total_sessions=TASKS, num_workers=4, prefix='phaseA1')
FOLDER = dict(imageneta='imagenet-a', imagenetr='imagenet-r', cub200='cub')
SEEDS = (1993, 1994, 1995)


def settings(dataset, seed):
    with open(os.path.join(os.path.dirname(__file__), '..', '..', 'configs', f'{dataset}_t50.json')) as f:
        a = json.load(f)
    a.update(OVERRIDES, seed=seed, data_path=f'{RESEARCH}/datasets/aper/{FOLDER[dataset]}', router='crt (seed offset 0)')
    return a


def paths(dataset, seed):
    tag = f'phaseA1/{dataset}_t{TASKS}/{seed}'
    return f'{RESEARCH}/cache/{tag}', f'{RESEARCH}/checkpoints/{tag}', f'{RESEARCH}/logs/{tag}'
