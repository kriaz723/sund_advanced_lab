#--------------------------------------Steg1---------------------------------------
# Python built-in modules import
import sys
import json
import csv
import random

# Python package imports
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

sund.test_distribution()

# Load your IV data
with open("iv_data_formatted.json", "r") as f:
    data = json.load(f)

# Add all unique time points per experiment
for experiment in data:
    all_time_points = [0]
    for obs in data[experiment]["observables"]:
        all_time_points += data[experiment]["observables"][obs]["time"]
    data[experiment]["all_time_points"] = sorted(list(set(all_time_points)))


#-------------------------------Steg2------------------------------------------------------------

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
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Concentration (ng/mL)")
    ax.set_yscale("log")   # important for PK data

def find_subplot_layout(data):
    num_observables = len(data['observables'])
    num_rows = int(np.round(np.sqrt(num_observables)))
    num_cols = int(np.ceil(num_observables / num_rows))
    return num_rows, num_cols

def plot_data(data, face_color='k'):
    for experiment in data:
        fig = plt.figure()
        n_rows, n_cols = find_subplot_layout(data[experiment])

        plt_idx = 0
        for obs in data[experiment]['observables']:
            plt_idx += 1
            ax = fig.add_subplot(n_rows, n_cols, plt_idx)
            observable_data = data[experiment]['observables'][obs]

            plot_data_series(ax, observable_data, face_color=face_color)
            ax.set_title(f'{obs}')
            ax.legend()

        fig.suptitle(f'{experiment}')
        fig.tight_layout()

# Test plot
#plot_data(data)
#plt.show()

#----------------------------------Steg3--------------------------------------------
sund.install_model("mPBPK_kidney_v1.txt")
print(sund.installed_models())

mPBPK = sund.load_model("mPBPK_kidney_v1")

#-------------------------------Steg4------------------------------

# Create a simple test activity with IV dose at time 0
activity = sund.Activity(time_unit='d')
activity.add_output(
    type="piecewise_constant",
    name="IV_in",
    t=[0],
    f=[0, 1000]   # 1000 ug/kg = 1 mg/kg
)

test_simulation = sund.Simulation(
    models=mPBPK,
    activities=activity,
    time_unit='d'
)

time_points = np.linspace(0, 70, 1000)
test_simulation.simulate(time_vector=time_points)

features_dict = test_simulation.features_as_dict()
print(test_simulation.feature_names)
print(features_dict["PK_sim"][:10])

#------------------------------------Steg5---------------------------------

mPBPK_sims = {}

for experiment in data:
    activity = sund.Activity(time_unit="d")

    # Add outputs for each input in the data file
    for inp in data[experiment]["input"]:
        activity.add_output(
            type="piecewise_constant",
            name=inp,
            t=data[experiment]["input"][inp]["t"],
            f=[0] + data[experiment]["input"][inp]["f"]
        )

    mPBPK_sims[experiment] = sund.Simulation(
        models=mPBPK,
        activities=activity,
        time_unit='d',
        time_vector=data[experiment]['all_time_points']
    )


# ---------------- SUBSET data för att kunna dela upp simuleringarna ----------------
data_fit = {
    "diabetic_IV_phaseB": data["diabetic_IV_phaseB"],
    "diabetic_SC_phaseB": data["diabetic_SC_phaseB"],
}

mPBPK_sims_fit = {
    key: mPBPK_sims[key]
    for key in data_fit
}

#--------------------------Steg6-------------------------------
def plot_sim(ax, params, sim, time_points, feature_to_plot, color='b', label='Simulation'):
    sim.simulate(
        time_vector=time_points,
        parameter_values=params
    )

    sim_results = sim.features_as_dict()
    ax.plot(sim.time_vector, sim_results[feature_to_plot], color, label=label)

#-----------------------------Steg7---------------------------------
def plot_sim_with_data(params, sims, data, color='b'):
    for experiment in data:
        fig = plt.figure()
        n_rows, n_cols = find_subplot_layout(data[experiment])

        time_high_resolution = np.linspace(
            0,
            max(data[experiment]["all_time_points"][-1], 70), 
            1000
        )

        plt_idx = 0
        for obs in data[experiment]['observables']:
            plt_idx += 1
            ax = fig.add_subplot(n_rows, n_cols, plt_idx)

            plot_sim(ax, params, sims[experiment], time_high_resolution, obs, color)
            plot_data_series(ax, data[experiment]['observables'][obs], face_color='k')

            ax.set_title(f'{obs}')
            ax.legend()

        fig.suptitle(f'{experiment}')
        fig.tight_layout()

#--------------------------Steg8------------------------
param0_mPBPK = [
    1,         # F
    0.13,      # ka
    0.0532,    # Vp
    0.1,       # V1
    0.062,     # V2
    0.0075,    # Vk
    0.037,     # VL
    0.01,      # L1
    0.028,     # L2
    0.003,     # Lk
    0.95,      # RC1
    0.44,      # RC2
    0.44,      # RCk
    0.2,       # RCL
    0.0057,    # CL_NR
    0.0001,    # CL_R
    146600,    # MW
]

plot_sim_with_data(param0_mPBPK, mPBPK_sims_fit, data_fit)
plt.show()

#----------------------------Steg9--------------------------
def fcost(params, sims, data):
    cost = 0

    for experiment in data:
        try:
            sims[experiment].simulate(
                time_vector=data[experiment]['all_time_points'],
                parameter_values=params
            )

            sim_results = sims[experiment].features_as_dict()

            for obs in data[experiment]['observables'].keys():
                t_idx = np.searchsorted(
                    sims[experiment].time_vector,
                    data[experiment]['observables'][obs]['time']
                )

                y_sim = np.array(sim_results[obs])[t_idx]
                y = np.array(data[experiment]['observables'][obs]['mean'])
                sem = np.array(data[experiment]['observables'][obs]['sem'])

                cost += np.sum(np.square(((y_sim - y) / sem)))

        except Exception as e:
            if "CVODE" in str(e):
                cost += 1e29
            else:
                raise

    return cost

cost0 = fcost(param0_mPBPK, mPBPK_sims_fit, data_fit)
print(f"Initial cost: {cost0}")

#-------------------------Steg10------------------------------
dgf = 0
for experiment in data_fit:
    for obs in data_fit[experiment]['observables'].keys():
        dgf += np.count_nonzero(np.isfinite(data_fit[experiment]['observables'][obs]['sem']))

chi2_limit = chi2.ppf(0.95, dgf)

print(f"Degrees of freedom: {dgf}")
print(f"Chi2 limit: {chi2_limit}")
print(f"Initial cost > limit?: {cost0 > chi2_limit}")

#------------------Steg11: Optimize 2 parameters ---------------------

def callback(x, file_name):
    with open(f"./{file_name}.json", "w") as file:
        out = {"x": x}
        json.dump(out, file, cls=NumpyArrayEncoder)

param_guess_mPBPK = param0_mPBPK.copy()

param_guess_2 = [
    param_guess_mPBPK[14],   # CL_NR
    param_guess_mPBPK[15]    # CL_R
]

param_guess_2_log = np.log(param_guess_2)

bounds_2_log = Bounds(
    [np.log(1e-4), np.log(1e-5)],
    [np.log(5e-2), np.log(5e-3)]
)

def fcost_2params_log(params_log, sims, data, fixed_params):

    params_2 = np.exp(params_log)

    params_full = fixed_params.copy()

    params_full[14] = params_2[0]   # CL_NR
    params_full[15] = params_2[1]   # CL_R

    return fcost(params_full, sims, data)

def callback_2params_log(x, convergence):
    callback(np.exp(x), file_name="mPBPK_2param_temp")

args_2 = (mPBPK_sims_fit, data_fit, param_guess_mPBPK)

res_2 = differential_evolution(
    func=fcost_2params_log,
    bounds=bounds_2_log,
    args=args_2,
    x0=param_guess_2_log,
    callback=callback_2params_log,
    disp=True
)

best_2 = np.exp(res_2["x"])

p_opt_2 = param_guess_mPBPK.copy()

p_opt_2[14] = best_2[0]   # CL_NR
p_opt_2[15] = best_2[1]   # CL_R

print("\nOptimized CL_NR and CL_R:")

print(f"CL_NR = {p_opt_2[14]}")
print(f"CL_R  = {p_opt_2[15]}")

print(f"Optimized cost = {fcost(p_opt_2, mPBPK_sims_fit, data_fit)}")

print(f"Chi2 limit = {chi2_limit}")

print(f"Cost > limit?: {fcost(p_opt_2, mPBPK_sims_fit, data_fit) > chi2_limit}")

plot_sim_with_data(p_opt_2, mPBPK_sims_fit, data_fit)

plt.show()

if res_2["fun"] < chi2_limit:

    file_name = f"mPBPK_diabeticB_2param_{res_2['fun']:.3f}.json"

    res_2_save = res_2.copy()

    res_2_save["x"] = best_2.tolist()

    with open(file_name, "w") as file:
        json.dump(res_2_save, file, cls=NumpyArrayEncoder)

#------------------------------Steg12: Uncertainty 2 parameters -----------------

all_params = []

def fcost_uncertainty_2params_log(params_log, sims, data, fixed_params, chi2_limit):
    params_2 = np.exp(params_log)

    params_full = fixed_params.copy()
    params_full[14] = params_2[0]   # CL_NR
    params_full[15] = params_2[1]   # CL_R

    cost = fcost(params_full, sims, data)

    if cost < chi2_limit:
        all_params.append(params_full.copy())

    return cost

args_unc = (mPBPK_sims_fit, data_fit, p_opt_2, chi2_limit)

for i in range(5):
    print(f"\nRun {i+1}")

    res_unc = differential_evolution(
        func=fcost_uncertainty_2params_log,
        bounds=bounds_2_log,
        args=args_unc,
        x0=param_guess_2_log,
        disp=True
    )

    param_guess_2_log = res_unc["x"]

print(f"Number of accepted parameter sets: {len(all_params)}")

with open("all_params_diabeticB_2param.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(all_params)


def plot_uncertainty(all_params, sims, data, n=200):

    random.shuffle(all_params)

    for experiment in data:
        fig = plt.figure()
        n_rows, n_cols = find_subplot_layout(data[experiment])

        time_high_resolution = np.linspace(
            0,
            max(data[experiment]["all_time_points"][-1], 70),
            1000
        )

        plt_idx = 0
        for obs in data[experiment]['observables']:
            plt_idx += 1
            ax = fig.add_subplot(n_rows, n_cols, plt_idx)

            for param in all_params[:n]:
                plot_sim(ax, param, sims[experiment], time_high_resolution, obs, 'b', '')

            plot_data_series(ax, data[experiment]['observables'][obs])
            ax.set_title(obs)
            ax.legend()

        fig.suptitle(experiment)
        fig.tight_layout()


plot_uncertainty(all_params, mPBPK_sims_fit, data_fit)
plt.show()