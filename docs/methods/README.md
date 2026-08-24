# Fidelity labels

`cdm` is the only training method. It follows the CDM paper's Algorithm 1 for
the dynamic continuous schedule, gradient-free Euler backward simulation, the
target-shifted DM kernel at on-trajectory anchors, the off-trajectory CDM kernel
at velocity-extrapolated points, the fake-score flow-matching update, and the
student EMA, with the CA term removed by design (`alpha = 0`). The PI0.5-clone
fake score, the 7↔32 coordinate bridge, expert-observation conditioning, and
FP32 master weights are the VLA adaptations; see `docs/cdm_fidelity.md` and
`src/cdm_policy/methods/cdm/README.md`.
