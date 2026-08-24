# Method programs

`cdm/` contains the one concrete `TrainingProgram`: model graph, losses, phase
ordering, optimizer ownership, provenance, and a README. It consumes expert
observations only, queries the frozen online PI0.5 teacher, and trains the
PI0.5-clone fake score. `flow_objectives.py` holds the shared rectified-flow
utilities (time shift/grids, uniform time sampling, corruption, clean
prediction, executable-coordinate masks). There is no method registry based on
declared strings: the CLI selects the explicit builder and fails if an asset is
missing.
