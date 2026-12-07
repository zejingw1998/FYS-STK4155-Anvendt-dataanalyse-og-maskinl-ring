
import os
import time
import torch
import matplotlib.pyplot as plt
from functions import finite_difference,analytical_solution
from neuralnetwork import NeuralNetwork,trial_solution,cost_function

os.makedirs("Figures",exist_ok=True)

#Error bars (min/max over seeds), u=0 baseline,
#lr=0.1 added, error vs time plot with FD, savefig. run_model now also returns min and max error.



#Random seed

torch.set_default_dtype(torch.float64)
torch.manual_seed(2026)


#Training settings

quick_D = False #True for a short test
n_epochs_D = 1500 if not quick_D else 5
seeds_D = [2026,2027,2028]
n_boundary_D = 100
t_max_D = 0.5
results_D = []


#Train one network

#LLM-assisted: ChatGPT (OpenAI), November 2026
def run_model(method="pinn",nodes=32,layers=2,activation="tanh",n_points=400,placement="random",w_initial=1.0,w_boundary=1.0,optimizer_name="adam",lr=0.01):
    errors = []
    times = []

    for seed in seeds_D:
        torch.manual_seed(seed)

        model = NeuralNetwork(nodes,layers,activation)

        #Training points
        if placement=="grid":
            n = int(n_points**0.5)
            x = torch.linspace(0,1,n+2)[1:-1]
            t = torch.linspace(0,t_max_D,n+1)[1:]
            X,T = torch.meshgrid(x,t,indexing="ij")
            x_train = X.reshape(-1,1)
            t_train = T.reshape(-1,1)
        else:
            x_train = torch.rand(n_points,1)
            t_train = t_max_D*torch.rand(n_points,1)

        x_initial = torch.rand(n_boundary_D,1)
        t_boundary = t_max_D*torch.rand(n_boundary_D,1)

        if optimizer_name=="sgd":
            optimizer = torch.optim.SGD(model.parameters(),lr=lr)
        elif optimizer_name=="rmsprop":
            optimizer = torch.optim.RMSprop(model.parameters(),lr=lr)
        else:
            optimizer = torch.optim.Adam(model.parameters(),lr=lr)

        start = time.perf_counter()

        for epoch in range(n_epochs_D):
            optimizer.zero_grad()
            loss = cost_function(model,x_train,t_train,x_initial,t_boundary,method,w_initial,w_boundary)
            loss.backward()
            optimizer.step()

            if not torch.isfinite(loss):
                break

        seconds = time.perf_counter()-start
        times.append(seconds)

        #Validation points
        x = torch.linspace(0,1,101)
        t = torch.linspace(0,t_max_D,51)
        X,T = torch.meshgrid(x,t,indexing="ij")
        xx = X.reshape(-1,1)
        tt = T.reshape(-1,1)

        with torch.no_grad():
            if method=="hard":
                u = trial_solution(model,xx,tt)
            else:
                u = model(xx,tt)

        u_exact = analytical_solution(xx,tt)
        error = torch.sqrt(torch.sum((u-u_exact)**2)/torch.sum(u_exact**2)).item()
        errors.append(error)

    error = sum(errors)/len(errors)
    seconds = sum(times)/len(times)
    parameters = sum(p.numel() for p in model.parameters())

    print(method,"error:",round(error,6),"min:",round(min(errors),6),"max:",round(max(errors),6),"time:",round(seconds,2),"parameters:",parameters)

    results_D.append([method,layers,nodes,activation,n_points,placement,w_initial,w_boundary,optimizer_name,lr,error,seconds,parameters,min(errors),max(errors)])

    return error,seconds,parameters,min(errors),max(errors)


#Hidden layers and nodes

nodes_values_D = [16,32,64]
layers_values_D = [1,2,3]

plt.figure()

for method in ["hard","pinn"]:
    for layers in layers_values_D:
        errors = []
        low = []
        high = []

        for nodes in nodes_values_D:
            error,seconds,parameters,error_min,error_max = run_model(method,nodes,layers)
            errors.append(error)
            low.append(error-error_min)
            high.append(error_max-error)

        plt.errorbar(nodes_values_D,errors,yerr=[low,high],marker="o",capsize=3,label=f"{method}, layers={layers}")

plt.xlabel("Nodes per layer")
plt.ylabel("Relative L2 Error")
plt.yscale("log")
plt.title("Hidden Layers and Nodes (mean, min and max over 3 seeds)")
plt.legend(fontsize="small")
plt.grid(True)
plt.tight_layout()
plt.savefig("Figures/Hidden_Layers_and_Nodes_D.png",dpi=150)
plt.show()


#Activation functions

activation_values_D = ["tanh","sigmoid","relu","softplus"]

plt.figure()

for method in ["hard","pinn"]:
    errors = []
    low = []
    high = []

    for activation in activation_values_D:
        error,seconds,parameters,error_min,error_max = run_model(method,activation=activation)
        errors.append(error)
        low.append(error-error_min)
        high.append(error_max-error)

    plt.errorbar(activation_values_D,errors,yerr=[low,high],marker="o",capsize=3,label=method)

#Relative L2 error of u=0 is exactly 1
plt.axhline(1.0,color="gray",linestyle="--",label="u = 0 baseline")
plt.xlabel("Activation function")
plt.ylabel("Relative L2 Error")
plt.yscale("log")
plt.title("Activation Functions (mean, min and max over 3 seeds)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Figures/Activation_Functions_D.png",dpi=150)
plt.show()


#Number and placement of training points

points_values_D = [100,400,900]

plt.figure()

for method in ["hard","pinn"]:
    for placement in ["random","grid"]:
        errors = []
        low = []
        high = []

        for n_points in points_values_D:
            error,seconds,parameters,error_min,error_max = run_model(method,n_points=n_points,placement=placement)
            errors.append(error)
            low.append(error-error_min)
            high.append(error_max-error)

        plt.errorbar(points_values_D,errors,yerr=[low,high],marker="o",capsize=3,label=f"{method}, {placement}")

plt.xlabel("Interior points")
plt.ylabel("Relative L2 Error")
plt.yscale("log")
plt.title("Collocation Points (mean, min and max over 3 seeds)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Figures/Collocation_Points_D.png",dpi=150)
plt.show()


#PINN loss weights

weight_values_D = [0.1,1.0,10.0]

plt.figure()

for kind in ["initial","boundary"]:
    errors = []
    low = []
    high = []

    for weight in weight_values_D:
        if kind=="initial":
            error,seconds,parameters,error_min,error_max = run_model("pinn",w_initial=weight)
        else:
            error,seconds,parameters,error_min,error_max = run_model("pinn",w_boundary=weight)

        errors.append(error)
        low.append(error-error_min)
        high.append(error_max-error)

    plt.errorbar(weight_values_D,errors,yerr=[low,high],marker="o",capsize=3,label=kind)

plt.xlabel("Weight")
plt.ylabel("Relative L2 Error")
plt.xscale("log")
plt.yscale("log")
plt.title("PINN Loss Weights (mean, min and max over 3 seeds)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Figures/PINN_Loss_Weights_D.png",dpi=150)
plt.show()


#Optimizer and learning rate

learning_rates_D = [0.001,0.01,0.1]

plt.figure()

for method in ["hard","pinn"]:
    for optimizer_name in ["adam","sgd","rmsprop"]:
        errors = []
        low = []
        high = []

        for lr in learning_rates_D:
            error,seconds,parameters,error_min,error_max = run_model(method,optimizer_name=optimizer_name,lr=lr)
            errors.append(error)
            low.append(error-error_min)
            high.append(error_max-error)

        plt.errorbar(learning_rates_D,errors,yerr=[low,high],marker="o",capsize=3,label=f"{method}, {optimizer_name}")

plt.axhline(1.0,color="gray",linestyle="--",label="u = 0 baseline")
plt.xlabel("Learning rate")
plt.ylabel("Relative L2 Error")
plt.xscale("log")
plt.yscale("log")
plt.title("Optimizer and Learning Rate (mean, min and max over 3 seeds)")
plt.legend(fontsize="small")
plt.grid(True)
plt.tight_layout()
plt.savefig("Figures/Optimizer_and_Learning_Rate_D.png",dpi=150)
plt.show()


#Computational cost

plt.figure()

for method in ["hard","pinn"]:
    parameters = []
    times = []

    for row in results_D[:18]:
        if row[0]==method:
            parameters.append(row[12])
            times.append(row[11])

    plt.scatter(parameters,times,label=method)

plt.xlabel("Number of parameters")
plt.ylabel("Training Time (s)")
plt.title("Computational Cost")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Figures/Computational_Cost_D.png",dpi=150)
plt.show()


#Error against time, networks from the layer and node scan and FD

plt.figure()

for method in ["hard","pinn"]:
    errors = []
    times = []

    for row in results_D[:18]:
        if row[0]==method:
            errors.append(row[10])
            times.append(row[11])

    plt.scatter(times,errors,label=method)

#FD: relative L2 error on its own grid at the same 51 time points
for nx in [10,100]:
    start = time.perf_counter()
    finite_difference(nx,t_max_D)
    seconds = time.perf_counter()-start

    top = 0.0
    bottom = 0.0

    for t in torch.linspace(0,t_max_D,51):
        x,u = finite_difference(nx,t.item())
        u_exact = analytical_solution(x,t.item())
        top += torch.sum((u-u_exact)**2).item()
        bottom += torch.sum(u_exact**2).item()

    error = (top/bottom)**0.5
    print("FD nx =",nx,"error:",error,"time:",seconds)

    plt.scatter([seconds],[error],marker="s",label=f"FD nx={nx}")

plt.xlabel("Time (s)")
plt.ylabel("Relative L2 Error")
plt.xscale("log")
plt.yscale("log")
plt.title("Error against Computational Cost")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Figures/Error_vs_Time_D.png",dpi=150)
plt.show()


"""
hard error: 0.027984 min: 0.026926 max: 0.029088 time: 3.82 parameters: 65
hard error: 0.013457 min: 0.011518 max: 0.014715 time: 5.6 parameters: 129
hard error: 0.010409 min: 0.010067 max: 0.010606 time: 4.73 parameters: 257
hard error: 0.013944 min: 0.005095 max: 0.030311 time: 4.22 parameters: 337
hard error: 0.003366 min: 0.001415 max: 0.006318 time: 5.47 parameters: 1185
hard error: 0.005957 min: 0.000836 max: 0.014811 time: 7.66 parameters: 4417
hard error: 0.006835 min: 0.004902 max: 0.008541 time: 5.71 parameters: 609
hard error: 0.004488 min: 0.003003 max: 0.007144 time: 7.39 parameters: 2241
hard error: 0.011521 min: 0.001928 max: 0.023324 time: 11.82 parameters: 8577
pinn error: 0.153854 min: 0.144554 max: 0.160406 time: 2.69 parameters: 65
pinn error: 0.146489 min: 0.125898 max: 0.160415 time: 2.77 parameters: 129
pinn error: 0.151153 min: 0.124944 max: 0.166206 time: 3.71 parameters: 257
pinn error: 0.038935 min: 0.011197 max: 0.091771 time: 4.06 parameters: 337
pinn error: 0.019181 min: 0.007623 max: 0.03616 time: 5.49 parameters: 1185
pinn error: 0.014341 min: 0.00939 max: 0.019703 time: 8.35 parameters: 4417
pinn error: 0.02784 min: 0.009164 max: 0.038437 time: 5.09 parameters: 609
pinn error: 0.011876 min: 0.004789 max: 0.017573 time: 7.69 parameters: 2241
pinn error: 0.019981 min: 0.011308 max: 0.027883 time: 11.56 parameters: 8577
hard error: 0.003366 min: 0.001415 max: 0.006318 time: 5.33 parameters: 1185
hard error: 0.008247 min: 0.004492 max: 0.012169 time: 5.67 parameters: 1185
hard error: 0.344502 min: 0.330925 max: 0.357736 time: 4.68 parameters: 1185
hard error: 0.003965 min: 0.003081 max: 0.005659 time: 7.04 parameters: 1185
pinn error: 0.019181 min: 0.007623 max: 0.03616 time: 5.34 parameters: 1185
pinn error: 0.105982 min: 0.08837 max: 0.12422 time: 5.16 parameters: 1185
pinn error: 2.560289 min: 2.520526 max: 2.629778 time: 4.11 parameters: 1185
pinn error: 0.065873 min: 0.023772 max: 0.095951 time: 6.33 parameters: 1185
hard error: 0.012007 min: 0.003383 max: 0.025518 time: 3.83 parameters: 1185
hard error: 0.003366 min: 0.001415 max: 0.006318 time: 5.47 parameters: 1185
hard error: 0.007311 min: 0.002043 max: 0.017778 time: 7.63 parameters: 1185
hard error: 0.045246 min: 0.043992 max: 0.04711 time: 3.42 parameters: 1185
hard error: 0.012637 min: 0.012301 max: 0.012947 time: 4.92 parameters: 1185
hard error: 0.012372 min: 0.00799 max: 0.017577 time: 7.94 parameters: 1185
pinn error: 0.02112 min: 0.009585 max: 0.037846 time: 3.75 parameters: 1185
pinn error: 0.019181 min: 0.007623 max: 0.03616 time: 5.17 parameters: 1185
pinn error: 0.018692 min: 0.00831 max: 0.028553 time: 7.53 parameters: 1185
pinn error: 0.016774 min: 0.015785 max: 0.017524 time: 3.82 parameters: 1185
pinn error: 0.01291 min: 0.011633 max: 0.015387 time: 5.18 parameters: 1185
pinn error: 0.02953 min: 0.012384 max: 0.048496 time: 7.99 parameters: 1185
pinn error: 0.082842 min: 0.061816 max: 0.098549 time: 5.18 parameters: 1185
pinn error: 0.019181 min: 0.007623 max: 0.03616 time: 5.58 parameters: 1185
pinn error: 0.035351 min: 0.009168 max: 0.08759 time: 5.2 parameters: 1185
pinn error: 0.060047 min: 0.028647 max: 0.096029 time: 6.08 parameters: 1185
pinn error: 0.019181 min: 0.007623 max: 0.03616 time: 6.49 parameters: 1185
pinn error: 0.016336 min: 0.008423 max: 0.030004 time: 5.98 parameters: 1185
hard error: 0.098935 min: 0.090951 max: 0.107151 time: 5.99 parameters: 1185
hard error: 0.003366 min: 0.001415 max: 0.006318 time: 5.68 parameters: 1185
hard error: 0.584966 min: 0.011433 max: 0.880751 time: 5.5 parameters: 1185
hard error: 0.726662 min: 0.686737 max: 0.754577 time: 5.15 parameters: 1185
hard error: 0.057717 min: 0.050502 max: 0.062206 time: 5.08 parameters: 1185
hard error: 0.092476 min: 0.083101 max: 0.100438 time: 5.56 parameters: 1185
hard error: 0.025458 min: 0.018519 max: 0.030176 time: 5.33 parameters: 1185
hard error: 0.098116 min: 0.073389 max: 0.143945 time: 5.97 parameters: 1185
hard error: 0.973511 min: 0.763719 max: 1.085292 time: 5.71 parameters: 1185
pinn error: 0.057866 min: 0.040708 max: 0.073488 time: 5.32 parameters: 1185
pinn error: 0.019181 min: 0.007623 max: 0.03616 time: 5.34 parameters: 1185
pinn error: 0.475627 min: 0.267949 max: 0.854021 time: 5.23 parameters: 1185
pinn error: 0.820843 min: 0.814526 max: 0.830653 time: 4.91 parameters: 1185
pinn error: 0.562632 min: 0.559066 max: 0.565912 time: 4.83 parameters: 1185
pinn error: inf min: 0.742217 max: inf time: 2.16 parameters: 1185
pinn error: 0.305155 min: 0.242976 max: 0.403112 time: 5.2 parameters: 1185
pinn error: 0.355167 min: 0.271943 max: 0.50934 time: 4.83 parameters: 1185
pinn error: 7.026847 min: 6.750782 max: 7.513606 time: 5.03 parameters: 1185
FD nx = 10 error: 0.007701580743647321 time: 0.0029069029999391205
FD nx = 100 error: 7.746210477053765e-05 time: 0.3428597589997935
"""
