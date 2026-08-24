# Python package map

`config.py` loads and validates immutable YAML contracts. `cli.py` defines the
data, teacher, train, and evaluation verbs. `backends/` isolates pinned LeRobot
internals and action coordinates. `data/` owns the single expert schema.
`methods/` owns the CDM program graph (schedule, simulation, losses, fake score,
EMA, precision). `training/` owns deterministic DataLoaders, optimizers, and
full resume. `evaluation/` owns policy loading, complete LIBERO/LIBERO-Plus
episodes, and paired statistics. `integration/` owns the real fixed-noise PI0.5
parity check.

Public tensors are torch tensors. Canonical LIBERO actions are `[B,50,7]`;
checkpoint flow actions are `[B,50,32]`; valid masks are boolean `[B,50]` with
`True` meaning an environment target exists. Each subdirectory README records
coordinates, gradients, randomness, data dependencies, and checkpoint behavior.
