import logging

import numpy as np

from utils.data import get_data


class DataManager(object):
    """Class order and task split (PyCIL protocol: np.random.seed(seed); np.random.permutation(n_classes))."""

    def __init__(self, dataset, shuffle, seed, init_cls, increment, args):
        if init_cls != increment:
            raise ValueError('SoftHull uses equal-size tasks: init_cls must equal increment')
        self.dataset_name = dataset
        self.train_aug, self.train_eval, y, self.test_eval, yt, self.nb_classes = get_data(dataset, args['data_path'], args['backbone'])
        self.y_train = np.asarray(y); self.y_test = np.asarray(yt)
        if shuffle:
            np.random.seed(seed); order = np.random.permutation(self.nb_classes).tolist()
        else:
            order = list(range(self.nb_classes))
        self._class_order = order
        self.increment = increment
        self.nb_tasks = min(args.get('total_sessions', self.nb_classes // increment), self.nb_classes // increment)
        logging.info('{}: {} train / {} test images, {} classes, {} tasks of {}'.format(
            dataset, len(self.y_train), len(self.y_test), self.nb_classes, self.nb_tasks, increment))
        logging.info('class order: {}'.format(order))

    def get_task_classes(self, task):
        return self._class_order[task * self.increment:(task + 1) * self.increment]

    def get_task_rows(self, task):
        return np.flatnonzero(np.isin(self.y_train, self.get_task_classes(task)))
