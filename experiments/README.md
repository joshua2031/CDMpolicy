# Experiments

`pi05_flow_parity/` is a real one-batch integration experiment with fixed noise
and Euler grid that validates the frozen PI0.5 teacher integration. The main
paired-seed LIBERO comparison protocol lives in `docs/experiment_protocol.md`,
and its comparison inputs under `configs/experiments/`. Mathematical synthetic
fixtures live only in `tests/`; no synthetic generator is presented as an
experiment.
