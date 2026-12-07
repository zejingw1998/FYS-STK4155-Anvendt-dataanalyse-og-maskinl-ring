
import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from functions import finite_difference,analytical_solution,MSE,MaxError
from neuralnetwork import NeuralNetwork,trial_solution,cost_function

os.makedirs("Figures",exist_ok=True)


#Random seed

torch.set_default_dtype(torch.float64)
seeds_C = [2026,2027,2028] #the first seed is used for the figures


#Training points

t_max_C = 0.5
n_points_C = 400
n_boundary_C = 100


#Training Neural Networks



models_C = {}
losses_C = {}
times_C = {}
errors_C = {}

for method in ["hard","pinn"]:
    errors_C[method] = []
    times = []

    for seed in seeds_C:
        torch.manual_seed(seed)
        model = NeuralNetwork()

        #Interior points
        x_train_C = torch.rand(n_points_C,1)
        t_train_C = t_max_C*torch.rand(n_points_C,1)

        #Initial condition points
        x_initial_C = torch.rand(n_boundary_C,1)

        #Boundary condition points
        t_boundary_C = t_max_C*torch.rand(n_boundary_C,1)

        optimizer = torch.optim.Adam(model.parameters(),lr=0.01)

        history = []
        start = time.time()

        for epoch in range(1500):
            optimizer.zero_grad()

            loss = cost_function(model,x_train_C,t_train_C,x_initial_C,t_boundary_C,method)
            loss.backward()
            optimizer.step()

            history.append(loss.item())

            if (epoch+1)%500==0:
                print(method,seed,epoch+1,loss.item())

        times.append(time.time()-start)

        #Relative L2 error on the same grid as in part_d
        x = torch.linspace(0,1,101)
        t = torch.linspace(0,t_max_C,51)
        X,T = torch.meshgrid(x,t,indexing="ij")
        xx = X.reshape(-1,1)
        tt = T.reshape(-1,1)

        with torch.no_grad():
            if method=="hard":
                u = trial_solution(model,xx,tt)
            else:
                u = model(xx,tt)

        u_exact = analytical_solution(xx,tt)
        errors_C[method].append(torch.sqrt(torch.sum((u-u_exact)**2)/torch.sum(u_exact**2)).item())

        #Keep the first seed for the figures
        if seed==seeds_C[0]:
            models_C[method] = model
            losses_C[method] = history

    times_C[method] = sum(times)/len(times)

    print(method,"Relative L2 Error:",sum(errors_C[method])/len(errors_C[method]),"min:",min(errors_C[method]),"max:",max(errors_C[method]))
    print(method,"Training Time:",times_C[method])


#Training Loss

plt.figure()

#The two losses are not the same quantity, so the labels say what is inside
plt.plot(losses_C["hard"],label="Hard NN (PDE term only)")
plt.plot(losses_C["pinn"],label="PINN (PDE + initial + boundary)")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"Training Loss, seed={seeds_C[0]}")
plt.yscale("log")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Figures/Training_Loss_C.png",dpi=150)
plt.show()


#Compare Solutions

t_values_C = [0.1,0.5]
x_plot_C = torch.linspace(0,1,1001).reshape(-1,1)

for t in t_values_C:

    t_plot_C = torch.full_like(x_plot_C,t)
    u_exact_C = analytical_solution(x_plot_C,t)

    x10,u10 = finite_difference(10,t)
    x100,u100 = finite_difference(100,t)

    with torch.no_grad():
        u_hard_C = trial_solution(models_C["hard"],x_plot_C,t_plot_C)
        u_pinn_C = models_C["pinn"](x_plot_C,t_plot_C)

    plt.figure()

    plt.plot(x_plot_C,u_exact_C,label="Analytical",color="black",linestyle="--",zorder=3)
    plt.plot(x10,u10,"o",label="FD nx=10")
    plt.plot(x100,u100,label="FD nx=100")
    plt.plot(x_plot_C,u_hard_C,label="Hard NN")
    plt.plot(x_plot_C,u_pinn_C,label="PINN")

    plt.xlabel("x")
    plt.ylabel("u(x,t)")
    plt.title(f"Solutions at t={t}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"Figures/Solution_t{t}_C.png",dpi=150)
    plt.show()


    #Absolute Error

    plt.figure()

    plt.plot(x10,torch.abs(analytical_solution(x10,t)-u10),label="FD nx=10")
    plt.plot(x100,torch.abs(analytical_solution(x100,t)-u100),label="FD nx=100")
    plt.plot(x_plot_C,torch.abs(u_exact_C-u_hard_C),label="Hard NN")
    plt.plot(x_plot_C,torch.abs(u_exact_C-u_pinn_C),label="PINN")

    plt.xlabel("x")
    plt.ylabel("Absolute Error")
    plt.title(f"Absolute Error at t={t}")
    plt.yscale("log") #log scale so FD nx=100 is visible
    plt.ylim(bottom=1e-8)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"Figures/Absolute_Error_t{t}_C.png",dpi=150)
    plt.show()

    print("t =",t)
    print("Hard NN MSE:",MSE(u_exact_C,u_hard_C).item())
    print("PINN MSE:",MSE(u_exact_C,u_pinn_C).item())
    print("Hard NN Max Error:",MaxError(u_exact_C,u_hard_C).item())
    print("PINN Max Error:",MaxError(u_exact_C,u_pinn_C).item())

    #Max error divided by the max of the exact solution, the solution is small at t=0.5
    print("Hard NN Relative Max Error:",(MaxError(u_exact_C,u_hard_C)/torch.max(torch.abs(u_exact_C))).item())
    print("PINN Relative Max Error:",(MaxError(u_exact_C,u_pinn_C)/torch.max(torch.abs(u_exact_C))).item())
    print("FD nx=100 Relative Max Error:",(MaxError(analytical_solution(x100,t),u100)/torch.max(torch.abs(u_exact_C))).item())


#Error over the domain

x_grid_C = torch.linspace(0,1,51)
t_grid_C = torch.linspace(0,0.5,51)

X_C,T_C = torch.meshgrid(x_grid_C,t_grid_C,indexing="ij")

u_exact_C = analytical_solution(X_C,T_C)

with torch.no_grad():
    u_hard_C = trial_solution(models_C["hard"],X_C.reshape(-1,1),T_C.reshape(-1,1)).reshape(51,51)
    u_pinn_C = models_C["pinn"](X_C.reshape(-1,1),T_C.reshape(-1,1)).reshape(51,51)

u_fd_C = torch.zeros_like(u_exact_C)

for j in range(len(t_grid_C)):
    x_fd,u_fd = finite_difference(50,t_grid_C[j].item())
    u_fd_C[:,j] = u_fd

#Same log color scale for all three, so the colors can be compared
vmax_C = max(torch.max(torch.abs(u_exact_C-u)).item() for u in [u_fd_C,u_hard_C,u_pinn_C])

for name,u in [("FD",u_fd_C),("Hard",u_hard_C),("PINN",u_pinn_C)]:

    error = torch.abs(u_exact_C-u)

    plt.figure()
    plt.pcolormesh(X_C,T_C,torch.clamp(error,min=1e-7),shading="auto",norm=LogNorm(vmin=1e-7,vmax=vmax_C))
    plt.colorbar()
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title(f"{name} Absolute Error")
    plt.tight_layout()
    plt.savefig(f"Figures/{name}_Absolute_Error_C.png",dpi=150)
    plt.show()

    print(name,"Domain Max Error:",torch.max(error).item())


#Points between grid points

t = 0.1
x_fd,u_fd = finite_difference(10,t)

u_interp_C = np.interp(x_plot_C.flatten().numpy(),x_fd.numpy(),u_fd.numpy())
u_exact_C = analytical_solution(x_plot_C,t)

with torch.no_grad():
    u_hard_C = trial_solution(models_C["hard"],x_plot_C,torch.full_like(x_plot_C,t))
    u_pinn_C = models_C["pinn"](x_plot_C,torch.full_like(x_plot_C,t))

plt.figure()
plt.plot(x_plot_C,torch.abs(u_exact_C.flatten()-torch.tensor(u_interp_C)),label="FD Interpolation")
plt.plot(x_plot_C,torch.abs(u_exact_C-u_hard_C),label="Hard NN",color="C2") #same colors as the plots above
plt.plot(x_plot_C,torch.abs(u_exact_C-u_pinn_C),label="PINN",color="C3")

plt.xlabel("x")
plt.ylabel("Absolute Error")
plt.title("Error between grid points")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Figures/Error_Between_Grid_Points_C.png",dpi=150)
plt.show()


#Computational Cost

start = time.time()
finite_difference(100,0.5)
fd_time_C = time.time()-start

print("FD Time:",fd_time_C)
print("Hard NN Training Time:",times_C["hard"])
print("PINN Training Time:",times_C["pinn"])








"""
hard 2026 500 0.03278029144169414
hard 2026 1000 0.0040303168334163576
hard 2026 1500 0.0009755869234849593
hard 2027 500 0.021090554009273902
hard 2027 1000 0.005295369963395545
hard 2027 1500 0.0022498321125956513
hard 2028 500 0.03793998059215888
hard 2028 1000 0.005450415288740945
hard 2028 1500 0.001560743843678872
hard Relative L2 Error: 0.003365581321871626 min: 0.0014146998597067573 max: 0.006317706667527156
hard Training Time: 5.737248023351033
pinn 2026 500 0.0057201027505749125
pinn 2026 1000 0.019094418913371186
pinn 2026 1500 0.0008939723077826059
pinn 2027 500 0.003172915772168558
pinn 2027 1000 0.00092733618876467
pinn 2027 1500 0.0002912180782155229
pinn 2028 500 0.006298386779329172
pinn 2028 1000 0.0012892662630840876
pinn 2028 1500 0.00034351313995094676
pinn Relative L2 Error: 0.019180965933716022 min: 0.007622590849690465 max: 0.03616023476085703
pinn Training Time: 5.157078822453816
t = 0.1
Hard NN MSE: 1.4654275968369454e-07
PINN MSE: 0.00013076127123777642
Hard NN Max Error: 0.0005222835406334947
PINN Max Error: 0.01647891924831585
Hard NN Relative Max Error: 0.001401321588084106
PINN Relative Max Error: 0.04421403987372519
FD nx=100 Relative Max Error: 0.00011365938298815623
t = 0.5
Hard NN MSE: 3.965383874614212e-08
PINN MSE: 0.00012563010290268683
Hard NN Max Error: 0.00033147217942533155
PINN Max Error: 0.02525358866086358
Hard NN Relative Max Error: 0.046089760223488006
PINN Relative Max Error: 3.511401313315915
FD nx=100 Relative Max Error: 0.000568167745069238
FD Domain Max Error: 0.00016951608949028474
Hard Domain Max Error: 0.004167939503888052
PINN Domain Max Error: 0.03852871049925677
FD Time: 0.2488107681274414
Hard NN Training Time: 5.737248023351033
PINN Training Time: 5.157078822453816
"""
