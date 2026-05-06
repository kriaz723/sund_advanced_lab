# Python built-in modules import
import sys
import json
import csv
import random

# Python package imports (these needs to be installed)
import numpy as np
import matplotlib.pyplot as plt
import sund
from scipy.stats import chi2
from scipy.optimize import Bounds
from scipy.optimize import differential_evolution

# Setting up a custom encoder to be able to save numpy arrays later
from json import JSONEncoder
class NumpyArrayEncoder(JSONEncoder):
    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        return JSONEncoder.default(self, o)


sund.test_distribution() # This is just to test that everything (most likely) got installed correctly. You can remove this later

with open("data_sund_2026-03-18.json", "r") as f:
    data = json.load(f)
#print(data)

for experiment in data:
    all_time_points = []
    for obs in data[experiment]['observables']:
        all_time_points += data[experiment]['observables'][obs]['time']
    data[experiment]['all_time_points'] = sorted(list(set(all_time_points))) # Create a sorted list of all unique time points


data_validation = {}
data_validation['step_dose'] = data.pop('step_dose')

#print(f"Estimation data experiments: {data.keys()}")
#print(f"Validation data experiments: {data_validation.keys()}")


# Define a function to plot one data series (one observable in one experiment)
def plot_data_series(ax, obs_data, face_color='k', label='Data'):
    ax.errorbar(
        obs_data['time'], 
        obs_data['mean'], 
        obs_data['sem'], 
        label=label,
        linestyle='None', 
        marker='o', 
        markerfacecolor=face_color, 
        color='k', 
        capsize=5,
    )
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Phosphorylation (a.u.)")

def find_subplot_layout(data):
    num_observables = len(data['observables'])
    num_rows = int(np.round(np.sqrt(num_observables))) 
    num_cols = int(np.ceil(num_observables / num_rows))
    return num_rows, num_cols

def plot_data(data, face_color='k'):
    for experiment in data:
        fig = plt.figure() # create a new figure 
        n_rows, n_cols = find_subplot_layout(data[experiment])
        # iterate over all observables
        plt_idx = 0  # Instantiate a counter to keep track of the subplot index
        for obs in data[experiment]['observables']:
            plt_idx = plt_idx + 1 # Update the subplot index
            ax = fig.add_subplot(n_rows, n_cols, plt_idx) # create a new subplot in grid n_rows x n_cols at position plt_idx
            observable_data = data[experiment]['observables'][obs]

            plot_data_series(ax, observable_data, face_color=face_color)
            ax.set_title(f'{obs}')
            ax.legend() # Show the legend for the subplot

        fig.suptitle(f'{experiment}') # add a shared "Super"-title for the full figure
        fig.tight_layout() # autoformat the grid layout to make it look nice

#plot_data(data)
#plt.show()



#-------------------------BLOCK 1 SLUT----------------------------------------


# Install the model by using the SUND function 'install_model'
# To verify that the model has been installed try running 'installed_models' afterwards
sund.install_model('M1.txt')
#print(sund.installed_models())

# Load the model by using the SUND function 'load_model'
# The function returns the model object which should be stored in a variable, say 'm1'
m1 = sund.load_model("M1")

# Create an activity object, which sets A to 1 at t=5. 
activity = sund.Activity(time_unit='m')
activity.add_output(type="piecewise_constant", name="A", t = [5], f=[0, 1])

# Create a new Simulation object using the model and activity you have defined previously.
m1_simulation = sund.Simulation(
    models = m1, 
    activities= activity,  
    time_unit = m1.time_unit, # or explicitly with time_unit = 'm' 
    # time_vector = [...] # optional, can also be set later 
    )

# Simulate the m1_simulation object, for any of the experiments, remember to specify the time vector ([times to simulate]) and time_unit ('s' | 'm' | 'h' ). 
time_points = np.linspace(0, 60, 1000) # 1000 time points between 0 and 60.
m1_simulation.simulate(time_vector=time_points)

# Print the result of the simulation above using the convenience function .features_as_dict()
features_dict = m1_simulation.features_as_dict()
#print(f"Values after first simulation: {features_dict['Rp']}")

# Run two simulations with different parameter values, but the same initial conditions. 
m1_simulation.simulate(parameter_values=[1, 0.0001, 1000000, 1, 0.001])
#print(f"Simulation state values with first parameter set: {m1_simulation.state_values}")

m1_simulation.simulate(parameter_values=[1, 1, 100, 1, 1])
#print(f"Simulation state values with second parameter set: {m1_simulation.state_values}")


m1_sims = {} # Create an empty dictionary

for experiment in data:
    activity = sund.Activity(time_unit="m")

    # Add outputs for each input in the data file
    for inp in data[experiment]["input"]:
        activity.add_output(
            type = "piecewise_constant",
            name=inp,
            t = data[experiment]["input"][inp]['t'],
            f = [0] + data[experiment]["input"][inp]['f'] # [0] is used to add a basal value to the output (not defined in this data file)
        )

    # Create the simulation for the experiment
    m1_sims[experiment] = sund.Simulation(
        models = m1, # or what you named your model object to
        activities = activity,
        time_unit = 'm',
        time_vector = data[experiment]['all_time_points']
    )

# Define a function to plot the simulation
def plot_sim(ax, params, sim, time_points, feature_to_plot, color='b', label=None):
    # Setup, simulate, and plot the model
    sim.simulate(
        time_vector = time_points,
        parameter_values = params
    )

    # Extract simulation results as dict
    sim_results = sim.features_as_dict()
    ax.plot(sim.time_vector, sim_results[feature_to_plot], color, label=label)

# Define a function to plot the simulations together with the data
def plot_sim_with_data(params, sims, data, color='b'):
    for experiment in data:
        fig = plt.figure() # create a figure for each experiment 
        n_rows, n_cols = find_subplot_layout(data[experiment])
        time_high_resolution = np.linspace(
            data[experiment]["all_time_points"][0],  # from
            data[experiment]["all_time_points"][-1], # to
            1000 # with n=1000 steps
            ) # create a high resolution time vector for the simulation

        # iterate over all observables
        plt_idx = 0  # Instantiate a counter to keep track of the subplot index
        for obs in data[experiment]['observables']:
            plt_idx = plt_idx + 1 # Update the subplot index
            ax = fig.add_subplot(n_rows, n_cols, plt_idx) # create a new subplot in grid n_rows x n_cols at position plt_idx
            plot_sim(ax, params, sims[experiment], time_high_resolution, obs, color) # plot the simulation for the observable
            plot_data_series(ax, data[experiment]['observables'][obs], face_color='k')
            ax.set_title(f'{obs}')
            ax.legend() # Show the legend for the subplot

        fig.suptitle(f'{experiment}') # add a shared "Super"-title for the full figure
        fig.tight_layout() # autoformat the grid layout to make it look nice


param0_M1 = [1, 0.0001, 1000000, 1, 0.001] # = [k1, k2, kfeed, k4, k5]
plot_sim_with_data(param0_M1, m1_sims, data)
#plt.show()


#--------------------------BLOCK 2 SLUT---------------------------------------

# Define and use the cost function
def fcost(params, sims, data):
    cost=0
    for dose in data:
        try:
            sims[dose].simulate(
                time_vector = data[dose]['all_time_points'],
                parameter_values = params
            )
            sim_results = sims[dose].features_as_dict()

            for obs in data[dose]['observables'].keys(): # iterate over all observables
                # find the indexes of the features values that match the data points
                t_idx = np.searchsorted(sims[dose].time_vector, data[dose]['observables'][obs]['time']) 

                y_sim = np.array(sim_results[obs])[t_idx]
                y = np.array(data[dose]['observables'][obs]['mean'])
                sem = np.array(data[dose]['observables'][obs]['sem'])

                cost += np.sum(np.square(((y_sim - y) / sem)))

        except Exception as e:
            if "CVODE" in str(e):
                cost+= 1e29
            else:
                raise

    return cost

param0_M1 = [1, 0.0001, 1000000, 1, 0.001] # = [k1, k2, kfeed, k4, k5]
cost_M1 =  fcost(param0_M1, m1_sims, data)
#print(f"Cost of the M1 model: {cost_M1}")

param_fail = [-1e16, -1e16, -1e16, -1e16, -1e16] # = [k1, k2, kfeed, k4, k5]
cost_fail =  fcost(param_fail, m1_sims, data)
#print(f"Cost of the failed parameter set: {cost_fail}")


# Test if the model with the initial parameter values must be rejected
cost = fcost(param0_M1, m1_sims, data)
dgf=0
for dose in data:
    for obs in data[dose]['observables'].keys():
        dgf += np.count_nonzero(np.isfinite(data[dose]['observables'][obs]['sem']))
chi2_limit = chi2.ppf(0.95, dgf) # Here, 0.95 corresponds to 0.05 significance level
#print(f"Cost of the M1 model with initial parameters: {cost}")
#print(f"Chi2 limit: {chi2_limit}")
#print(f"Cost > limit (rejected?): {cost>chi2_limit}")


#------------------------BLOCK 3 SLUT-------------------------------------


# Improving the agreement manually

param_guess_M1 = [1, 0.0001, 1000000, 1, 0.001] # Change the values here and try to find a better agreement, if you tried to find a better agreement visually above, you can copy the values here

cost = fcost(param_guess_M1, m1_sims, data)
#print(f"Cost of the M1 model: {cost}")

dgf=0
for dose in data:
    for obs in data[dose]['observables'].keys():
        dgf += np.count_nonzero(np.isfinite(data[dose]['observables'][obs]['sem']))
chi2_limit = chi2.ppf(0.95, dgf)
#print(f"Chi2 limit: {chi2_limit}")
#print(f"Cost > limit (rejected?): {cost>chi2_limit}")

#plot_sim_with_data(param_guess_M1, m1_sims, data)

# Improving the agreement using optimization methods

def callback(x, file_name):
    with open(f"./{file_name}.json",'w') as file:
        out = {"x": x}
        json.dump(out,file, cls=NumpyArrayEncoder)

# param_guess_M1 = [1, 0.0001, 1000000, 1, 0.001] # or the values you found manually
args_M1 = (m1_sims, data)

# Setup for searching in log-scale
param_guess_M1_log = np.log(param_guess_M1)     
bounds_M1_log = Bounds([np.log(1e-6)]*len(param_guess_M1_log), [np.log(1e6)]*len(param_guess_M1_log)) # Create a bounds object needed for some of the solvers

def fcost_log(params_log, sims, data):
    params = np.exp(params_log)
    return fcost(params, sims, data)

def callback_log(x, file_name='M1-temp'):
    callback(np.exp(x), file_name=file_name)

# Setup for the specific optimizer
def callback_M1_evolution_log(x,convergence):
    callback_log(x, file_name='M1-temp-evolution')

res = differential_evolution(
    func=fcost_log, bounds=bounds_M1_log, args=args_M1, x0=param_guess_M1_log, callback=callback_M1_evolution_log, disp=True
) # This is the optimization
res['x'] = np.exp(res['x'])

# Save the result
#print(f"\nOptimized parameter values: {res['x']}")
#print(f"Optimized cost: {res['fun']}")
#print(f"chi2-limit: {chi2_limit}")
#print(f"Cost > limit (rejected?): {res['fun']>chi2_limit}")

if res['fun'] < chi2_limit: # Saves the parameter values, if the cost was below the limit. 
    file_name = f"M1 ({res['fun']:.3f}).json"
    with open(file_name,'w') as file:
        json.dump(res, file, cls=NumpyArrayEncoder) # We save the file as a .json file, and for that we have to convert the parameter values that is currently stored as a ndarray into a regular list

# Plot the simulation given the optimized parameters

p_opt_M1 = res['x']
#plot_sim_with_data(p_opt_M1, m1_sims, data)
#plt.show()


#-----------------------BLOCK 4 SLUT-----------------------------

# Setup for saving acceptable parameters
all_params_M1 = [] # Initiate an empty list to store all parameters that are below the chi2 limit

def fcost_uncertainty_M1(param_log, sims, data, dgf):
    param = np.exp(param_log)
    cost = fcost(param, sims, data)

    # Save the parameter set if the cost is below the limit
    if cost < chi2.ppf(0.95, dgf):
        all_params_M1.append(param)

    return cost

# Run the optimization a few times to save some parameters
args_M1_uncertainty = (m1_sims, data, dgf)
for i in range(0,5):
    res = differential_evolution(
        func=fcost_uncertainty_M1, bounds=bounds_M1_log, args=args_M1_uncertainty, x0=param_guess_M1_log, callback=callback_M1_evolution_log
    ) # This is the optimization
    param_guess_M1_log = res['x'] # update starting parameters 
#print(f"Number of parameter sets collected: {len(all_params_M1)}") # Prints now many parameter sets that were accepted

# Save the accepted parameters to a csv file
with open('all_params_M1.csv', 'w', newline='') as csv_file:
    writer = csv.writer(csv_file, delimiter=',')
    writer.writerows(all_params_M1)

def plot_uncertainty(all_params, sims, data, color='b', n_params_to_plot=500):
    random.shuffle(all_params)

    for experiment in data:
        fig = plt.figure() # create the figure 
        n_rows, n_cols = find_subplot_layout(data[experiment])
        time_high_resolution = np.linspace(
            data[experiment]["all_time_points"][0],  # from
            data[experiment]["all_time_points"][-1], # to
            1000 # with n=1000 steps
        ) # create a high resolution time vector for the simulation

        # iterate over all observables
        plt_idx = 0  # Instantiate a counter to keep track of the subplot index
        for obs in data[experiment]['observables']:
            plt_idx = plt_idx + 1 # Update the subplot index
            ax = fig.add_subplot(n_rows, n_cols, plt_idx) # create a new subplot in grid n_rows x n_cols at position plt_idx

            # Now we plot n_params_to_plot simulations for each observable
            for param in all_params[:n_params_to_plot]:
                plot_sim(ax, param, sims[experiment], time_high_resolution, obs, color)
            plot_data_series(ax, data[experiment]['observables'][obs])
            ax.set_title(f'{obs}')
            ax.legend() # Show the legend for the subplot

        fig.suptitle(f'{experiment}') # add a shared "Super"-title for the full figure
        fig.tight_layout() # autoformat the grid layout to make it look nice

# Plot the uncertainty
#plot_uncertainty(all_params_M1, m1_sims, data)
#plt.show()


#--------------------------BLOCK 5 SLUT-----------------------------------------


# Test the model against the evaluation experiment
#plot_data(data_validation, face_color='w')

# define validation activity
activity_validation_M1 = sund.Activity(time_unit='m')
activity_validation_M1.add_output(
    type="piecewise_constant",
    name= "A",
    t = data_validation['step_dose']['input']['A']['t'], 
    f=[0] + data_validation['step_dose']['input']['A']['f']
)

m1_validation = {}
m1_validation['step_dose'] = sund.Simulation(
    models = m1, activities = activity_validation_M1, 
    time_unit = 'm', time_vector = data_validation['step_dose']['all_time_points']
)

# Define the plot_sim_with_data function
def plot_validation_with_data(all_params, sims, data_validation, data, color='b', n_params_to_plot=500):
    random.shuffle(all_params)

    for experiment in data_validation:
        fig = plt.figure()
        n_rows, n_cols = find_subplot_layout(data_validation[experiment])
        time_high_resolution = np.linspace(
            data_validation[experiment]["all_time_points"][0],  # from
            data_validation[experiment]["all_time_points"][-1], # to
            1000 # with n=1000 steps
        ) # create a high resolution time vector for the simulation

        # iterate over all observables
        plt_idx = 0  # Instantiate a counter to keep track of the subplot index
        for obs in data_validation[experiment]['observables']:
            plt_idx = plt_idx + 1 # Update the subplot index
            ax = fig.add_subplot(n_rows, n_cols, plt_idx) # create a new subplot in grid n_rows x n_cols at position plt_idx

            # Now we plot n_params_to_plot simulations for each observable
            for param in all_params[:n_params_to_plot]:
                plot_sim(ax, param, sims[experiment], time_high_resolution, obs, color=color, label='')
            plot_data_series(ax, data_validation[experiment]['observables'][obs], face_color='none', label='Validation Data')
            plot_data_series(ax, data["dose1"]['observables'][obs], face_color='k')
            ax.set_title(f'Validation - {obs}')
            ax.legend() # Show the legend for the subplot

        fig.suptitle(f'{experiment}') # add a shared "Super"-title for the full figure
        fig.tight_layout() # autoformat the grid layout to make it look nice

plot_validation_with_data(all_params_M1, m1_validation, data_validation, data, color='b')
plt.show()

cost_m1_validation = fcost(p_opt_M1, m1_validation, data_validation)

dgf_validation=0
for experiment in data_validation:
    for obs in data_validation[experiment]['observables']:
        dgf_validation += np.count_nonzero(np.isfinite(data_validation[experiment]['observables'][obs]['sem']))
chi2_limit_validation = chi2.ppf(0.95, dgf_validation)

print(f"Cost (validation): {cost_m1_validation}")
print(f"Chi2 limit: {chi2_limit_validation}")
print(f"Cost > limit (rejected?): {cost_m1_validation>chi2_limit_validation}")

#----------------------BLOCK 6 SLUT---------------------------------------------