# min_npa

Minimal implimentation of Neural Particle Automata: growing a 2D morphology.

```
Kim, Pajouheshgar, Süsstrunk, Jakob, Park. "Neural Particle Automata:
Learning Self-Organizing Particle Dynamics." SIGGRAPH 2026, arXiv:2601.16096.
```

Each cell is a particle with a continuous position and a state vector. A
shared MLP maps an SPH perception of the particle's eps-neighborhood to a
position update dx and state update ds. Trained through the rollout with a
splatting loss, a disc of seeded particles grows into a target image and
regenerates when damaged.

The kernels (SPH perception, the fused training step, CUDA-graph rollouts)
live in kernels.py; plotting lives in vis.py. Run `python train.py` 
