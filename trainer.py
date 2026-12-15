import os
import os.path
import sys
import json
import logging
import copy
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import config_hash, count_parameters
import numpy as np

READOUTS = ('softhull', 'softhull_no_rescoring')


def train(args):
    seed_list = copy.deepcopy(args['seed'])
    device = copy.deepcopy(args['device'])

    for seed in seed_list:
        args['seed'] = seed
        args['device'] = device
        _train(args)


def _train(args):
    logdir = 'logs/{}/{}_{}/{}/{}'.format(args['dataset'], args['init_cls'], args['increment'], args['model_name'], args['prefix'])
    args['log_dir'] = logdir
    if not os.path.exists(logdir):
        os.makedirs(logdir)
    logfilename = os.path.join(logdir, '{}'.format(args['seed']))
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(filename)s] => %(message)s',
        handlers=[
            logging.FileHandler(filename=logfilename + '.log'),
            logging.StreamHandler(sys.stdout)
        ],
        force=True,
    )
    logging.getLogger('httpx').setLevel(logging.WARNING)
    print(logfilename)
    _set_device(args)
    args['config_hash'] = config_hash(args)
    print_args(args)
    # fsr_epochs is the task-1 epoch count of every router (the 'e<epochs>' part of a router spec)
    args['fsr_variants'] = [_with_epochs(v, args['fsr_epochs']) for v in args['fsr_variants']]
    args['continual_router'] = _with_epochs(args['continual_router'], args['fsr_epochs'])
    data_manager = DataManager(args['dataset'], args['shuffle'], args['seed'], args['init_cls'], args['increment'], args)
    args['class_order'] = data_manager._class_order
    model = factory.get_model(args['model_name'], args, data_manager)
    logging.info('Main network LoRA params: {}'.format(count_parameters(model.params)))

    curve = {m: [] for m in READOUTS}
    for task in range(data_manager.nb_tasks):
        model.incremental_train()
        rec = model.eval_task()
        model.after_task()
        for m in READOUTS:
            curve[m].append(rec[m]['top1'])
            logging.info('{} task {}: top1 {:.2f} (newest task {:.2f}) | curve {} | avg {:.2f}'.format(
                m, task + 1, 100 * rec[m]['top1'], 100 * rec[m]['new'], [round(100 * v, 2) for v in curve[m]],
                100 * float(np.mean(curve[m]))))

    summary = {m: dict(A_avg=float(np.mean(curve[m])), A_last=curve[m][-1], stages=model.curve[m]) for m in READOUTS}
    out = dict(settings={k: v for k, v in args.items() if k != 'device'}, readouts=summary, histories=model.histories, router_training=model.fsr_hist)
    with open(logfilename + '.json', 'w') as f:
        json.dump(out, f, indent=2, default=str)
    for m in READOUTS:
        logging.info('{}: A_last {:.2f}  A_avg {:.2f}'.format(m, 100 * summary[m]['A_last'], 100 * summary[m]['A_avg']))


def _with_epochs(spec, epochs):
    import re
    return re.sub(r'e\d+', 'e{}'.format(epochs), spec, count=1)


def _set_device(args):
    d = str(args['device']).split(',')[0]
    args['device'] = 'cpu' if d == '-1' else ('cuda' if d == '' else 'cuda:{}'.format(d))


def print_args(args):
    for key, value in args.items():
        logging.info('{}: {}'.format(key, value))
