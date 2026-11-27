"""Configuration data bundled with stepsic."""

import importlib.resources

import toml

# Numerical settings: method, accuracy and memory budgets (numerics.toml)
with importlib.resources.path('stepsic.config', 'numerics.toml') as _path:
    with open(_path, 'r') as _file:
        NUMERICS = toml.load(_file)
