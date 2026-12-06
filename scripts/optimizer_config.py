"""Validated optimizer selection and native hyperparameters for search experiments."""
from __future__ import annotations

import math

CAPABILITY = 'QALM_OPTIMIZERS_V1'
# default, minimum, maximum, integer-valued; mirrored by native validation.
PARAMETERS = {
    'qalm': {},
    'bandit': {
        'ucb_exploration': (2.0, 0, 100, False),
        'discount': (0.95, 0.000001, 1, False),
        'min_depth': (1, 1, 64, True),
        'max_depth': (0, 0, 64, True),
        'queue_limit': (2000, 2, 100000, True),
        'queue_keep': (0, 0, 99999, True),
    },
    'mcts': {
        'uct_exploration': (2.0, 0, 100, False),
        'widening_exponent': (0.5, 0.01, 1, False),
        'widening_coefficient': (1.0, 0.01, 100, False),
        'tree_limit': (2000, 2, 100000, True),
        'restart_interval': (0, 0, 1000000, True),
        'max_depth': (0, 0, 64, True),
        'queue_limit': (2000, 2, 100000, True),
        'queue_keep': (0, 0, 99999, True),
    },
    'vns': {
        'min_depth': (1, 1, 64, True),
        'max_depth': (0, 0, 64, True),
        'depth_step': (1, 1, 64, True),
        'trials_per_neighborhood': (0, 0, 1000000, True),
        'global_neighborhood': (1, 0, 1, True),
    },
    'annealing': {
        'initial_temperature': (0.0, 0, 1000000000, False),
        'temperature_scale': (0.05, 0.000000001, 100, False),
        'minimum_temperature': (1.0, 0.000000001, 1000000000, False),
        'cooling_ratio': (0.001, 0.000000001, 1, False),
        'proposal_depth': (0, 0, 64, True),
        'max_depth': (0, 0, 64, True),
        'proposals_per_pass': (0, 0, 1000000, True),
    },
}


def validate_optimizer(optimizer='qalm', parameters=None):
    if not isinstance(optimizer, str) or optimizer not in PARAMETERS:
        raise ValueError('optimizer must be qalm, bandit, mcts, vns, or annealing')
    parameters = {} if parameters is None else parameters
    if not isinstance(parameters, dict) or set(parameters) - PARAMETERS[optimizer].keys():
        raise ValueError(f'unknown or invalid {optimizer} optimizer_params')
    effective = {key: definition[0] for key, definition in PARAMETERS[optimizer].items()}
    for key, value in parameters.items():
        _, low, high, integral = PARAMETERS[optimizer][key]
        if (type(value) not in (int, float) or not low <= value <= high
                or not math.isfinite(value) or (integral and type(value) is not int)):
            raise ValueError(f'invalid {optimizer} parameter: {key}')
        effective[key] = int(value) if integral else float(value)
    if 'queue_keep' in effective and effective['queue_keep'] >= effective['queue_limit']:
        raise ValueError('queue_keep must be smaller than queue_limit')
    if (effective.get('max_depth', 0) and 'min_depth' in effective
            and effective['min_depth'] > effective['max_depth']):
        raise ValueError('min_depth must not exceed max_depth')
    if (effective.get('max_depth', 0) and 'proposal_depth' in effective
            and effective['proposal_depth'] > effective['max_depth']):
        raise ValueError('proposal_depth must not exceed max_depth')
    return effective


def native_arguments(config):
    """Leave the legacy argv unchanged when selection was not requested."""
    if 'optimizer' not in config and 'optimizer_params' not in config:
        return []
    optimizer = config.get('optimizer', 'qalm')
    parameters = validate_optimizer(optimizer, config.get('optimizer_params', {}))
    args = ['--optimizer', optimizer]
    for key, value in sorted(parameters.items()):
        args.extend(['--optimizer-param', f'{key}={value:.17g}'])
    return args
