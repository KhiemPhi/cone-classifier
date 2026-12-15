import json
import argparse
from trainer import train


def main():
    args = setup_parser().parse_args()
    param = load_json(args.config)
    args = vars(args)  # Converting argparse Namespace to a dict.
    args.update(param)  # Add parameters from json
    for k, v in (('seed', args.pop('seed_override')), ('total_sessions', args.pop('total_sessions_override')),
                 ('epochs', args.pop('epochs_override')), ('fsr_epochs', args.pop('fsr_epochs_override')),
                 ('retrain_epochs', args.pop('retrain_epochs_override')), ('prefix', args.pop('prefix_override'))):
        if v is not None:
            args[k] = [v] if k == 'seed' else v
    train(args)


def load_json(settings_path):
    with open(settings_path) as data_file:
        param = json.load(data_file)

    return param


def setup_parser():
    parser = argparse.ArgumentParser(description='SoftHull: exemplar-free class-incremental learning with transported cone memories.')
    parser.add_argument('--config', type=str, default='configs/imageneta.json',
                        help='Json file of settings.')
    parser.add_argument('--device', type=str, default='0')
    # optional overrides (smoke tests / reduced runs); the JSON values are the reported settings
    parser.add_argument('--seed', dest='seed_override', type=int, default=None)
    parser.add_argument('--total-sessions', dest='total_sessions_override', type=int, default=None)
    parser.add_argument('--epochs', dest='epochs_override', type=int, default=None)
    parser.add_argument('--fsr-epochs', dest='fsr_epochs_override', type=int, default=None)
    parser.add_argument('--retrain-epochs', dest='retrain_epochs_override', type=int, default=None)
    parser.add_argument('--prefix', dest='prefix_override', type=str, default=None)

    return parser


if __name__ == '__main__':
    main()
