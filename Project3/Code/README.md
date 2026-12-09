Code – Project 3

Python scripts for solving the one-dimensional heat equation with an explicit finite difference scheme, a neural network with hard-coded conditions and a PINN. All computations use PyTorch in double precision.

How to run

Install the packages from Project3/requirements.txt, then run the scripts from this folder:

bash
cd Project3/Code
python part_b.py
python part_c.py
python part_d.py

The scripts can be run in any order. Each one saves its figures in Figures/ (created automatically) and also shows them with Matplotlib. Close each plot window to let the script continue, or run for example MPLBACKEND=Agg python part_d.py to only save the figures.

Files
File	Content
functions.py	Initial condition, analytical solution, explicit finite difference scheme (Δt/Δx² ≤ 0.4), MSE and maximum error
neuralnetwork.py	Network class (number of layers, nodes and activation function as parameters), trial solution with hard-coded conditions, PDE residual with automatic differentiation, cost functions for the hard-coded network and the PINN
part_b.py	Finite difference scheme against the analytical solution
part_c.py	Hard-coded network and PINN compared with the finite difference scheme and the analytical solution
part_d.py	Hyperparameter scans and computing time

functions.py and neuralnetwork.py only contain functions and are imported by the other scripts.

Output of each script

part_b.py (a few seconds)

Prints the MSE and maximum error for Δx = 1/10 and 1/100 at t = 0.1 and 0.5, and the convergence order, which are used in Tables 1 and 2 of the report.
Figures: Finite_Difference_vs_Analytical_Solution_t{0.1,0.5}_B.png, Absolute_Error_t{0.1,0.5}_B.png, Maximum_Error_vs_dx_B.png (Figures 1–3).

part_c.py (about a minute)

Trains both networks (two hidden layers of 32 tanh nodes, Adam with learning rate 0.01, 1500 epochs) with seeds 2026, 2027 and 2028.
Prints the relative L2 errors (mean, min, max), the maximum and relative maximum errors at t = 0.1 and 0.5, and the training and finite difference times (Table 3).
Figures: Training_Loss_C.png, Solution_t{0.1,0.5}_C.png, Absolute_Error_t{0.1,0.5}_C.png, FD_Absolute_Error_C.png, Hard_Absolute_Error_C.png, PINN_Absolute_Error_C.png, Error_Between_Grid_Points_C.png (Figures 4–8). The figures use seed 2026.

part_d.py (around 20 minutes)

Varies one setting at a time from the baseline: layers and nodes, activation function, number and placement of collocation points, PINN loss weights, optimizer and learning rate. Each configuration is trained with the three seeds.
Prints one line per configuration with the mean, min and max relative L2 error, the training time and the number of parameters (Table 4 in the appendix), and the relative L2 error and time of the finite difference scheme (Table 3).
Figures: Hidden_Layers_and_Nodes_D.png, Activation_Functions_D.png, Collocation_Points_D.png, PINN_Loss_Weights_D.png, Optimizer_and_Learning_Rate_D.png, Computational_Cost_D.png, Error_vs_Time_D.png (Figures 9–14).
Set quick_D = True at the top of the file for a short test run with 5 epochs.
Reproducibility

The seeds are fixed in the scripts. Training times and the last digits of the errors can differ between machines and software versions.


