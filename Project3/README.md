# FYS-STK4155 – Project 3: Solving the One-Dimensional Heat Equation with Neural Networks

**Group members:** Zejing Wang, Zhenwei Liu
**Course:** FYS-STK4155 – Applied Data Analysis and Machine Learning, University of Oslo, Autumn 2026 (Path A)

## Project description

We solve the one-dimensional heat equation

u_t = u_xx,  x ∈ [0, 1],  t ∈ [0, 0.5],  u(x, 0) = sin(πx),  u(0, t) = u(1, t) = 0

with three methods and compare them with the analytical solution u(x, t) = exp(−π²t) sin(πx):

- an explicit finite difference scheme (forward difference in time, centred difference in space),
- a neural network with hard-coded initial and boundary conditions (trial function),
- a physics-informed neural network (PINN) with the conditions in the loss function.

The derivatives of the networks are computed with automatic differentiation in PyTorch. For the networks we also study the number of hidden layers and nodes, the activation function, the collocation points, the PINN loss weights, the optimizer and the learning rate, and the computational cost.

Main results (baseline network: two hidden layers of 32 tanh nodes, Adam with learning rate 0.01, 1500 epochs, mean over seeds 2026–2028):

| Method | Relative L2 error | Time |
| --- | --- | --- |
| Finite difference, Δx = 0.1 | 7.7e-3 | 0.003 s |
| Finite difference, Δx = 0.01 | 7.7e-5 | 0.34 s |
| Hard-coded network | 3.4e-3 | 5.5 s (training) |
| PINN | 1.9e-2 | 5.5 s (training) |

## Folder structure

| Folder / file | Content |
| --- | --- |
| [Report](Report/) | The report as a PDF |
| [Code](Code/) | Python scripts (see below) |
| [Figur](Figur/) | The figures used in the report, sorted by part (B, C, D) |
| [requirements.txt](requirements.txt) | Required Python packages |

## Installation

From the repository root:

```bash
python -m pip install -r Project3/requirements.txt
```

## Running the code

Run the scripts from the `Code` folder:

```bash
cd Project3/Code
python tests.py
python part_b.py
python part_c.py
python part_d.py
```

Each script saves its figures in `Code/Figures` and also shows them with Matplotlib. Close each plot window to let the script continue, or run for example `MPLBACKEND=Agg python part_d.py` to only save the figures.

| File | Description | Results in the report |
| --- | --- | --- |
| `functions.py` | Initial condition, analytical solution, explicit finite difference scheme, MSE and maximum error | Used by the other scripts |
| `neuralnetwork.py` | Network class, trial solution, PDE residual with automatic differentiation, cost functions for the hard-coded network and the PINN | Used by the other scripts |
| `tests.py` | Finite difference error against the exact discrete solution, trial solution at the boundaries, residual of the exact solution, initial cost for a zero network | Table 1 and the prediction column of Table 2 |
| `part_b.py` | Finite difference solutions for Δx = 1/10 and 1/100 at t = 0.1 and 0.5, absolute error and convergence | Figures 1–3, Table 2 |
| `part_c.py` | Trains the hard-coded network and the PINN with seeds 2026–2028 and compares them with the finite difference scheme and the analytical solution | Figures 4–8, Table 3 |
| `part_d.py` | Scans over layers and nodes, activation functions, collocation points, PINN loss weights, optimizers and learning rates, and computing time | Figures 9–14, Table 4 (appendix), finite difference L2 errors in Table 3 |

`part_d.py` trains 186 networks and takes around 20 minutes. Set `quick_D = True` at the top of the file for a short test run.

## Reproducibility

All network results use the seeds 2026, 2027 and 2028, and all hyperparameters are listed in the report. Training times and the last digits of the errors can differ between machines and software versions.

## Use of LLMs

See the section "Use of AI/LLM Tools" in the report. LLM-assisted functions in the code are marked with an `LLM-assisted` comment.
