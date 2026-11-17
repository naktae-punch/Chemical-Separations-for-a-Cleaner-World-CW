import numpy as np
from scipy.integrate import solve_ivp
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

data = pd.read_csv('isotherm_data.csv')

def get_isotherm(adsorbent_name, adsorbate_name):
    subset = data[(data['Adsorbent'] == adsorbent_name) & (data['Adsorbate'] == adsorbate_name)]
    P = subset['P_Pa'].values
    q = subset['q_mol_kg'].values
    mask = (P > 0) & (q > 0)
    return P[mask], q[mask]

def sips_isotherm(P, qm, Ks, ns):
    return qm * (Ks * P)**ns / (1 + (Ks * P)**ns)

def freundlich_isotherm(P, KF, alpha):
    return KF * P**alpha

def fit_isotherm(P, q, adsorbate):

    if adsorbate == 'N2':
        p0 = [max(q) * 1.5, 1 / np.median(P), 1]
        params, covariance = curve_fit(sips_isotherm, P, q, p0 = p0, bounds = ([0, 0, 0.05], [np.inf, np.inf, 5]), maxfev = 20000, x_scale = 'jac')
        
        qm, Ks, ns = params
        q_pred = sips_isotherm(P, *params)

        model_results = {'qm': qm, 'Ks': Ks, 'ns': ns}

        model_name = 'Sips'

    elif adsorbate == 'O2':
        alpha0 = 0.5
        KF0 = np.median(q / P**alpha0)
        p0 = [KF0, alpha0]

        params, covariance = curve_fit(freundlich_isotherm, P, q, p0 = p0, bounds = ([0, 0.01], [np.inf, 2]), maxfev = 20000, x_scale = 'jac')
        KF, alpha = params

        q_pred = freundlich_isotherm(P, *params)

        model_results = {'KF': KF, 'n': 1 / alpha}

        model_name = 'Freundlich'

    residuals = q - q_pred

    SS_res = np.sum(residuals**2)
    SS_tot = np.sum((q - np.mean(q))**2)

    R2 = 1 - SS_res / SS_tot

    RMSE = np.sqrt(np.mean(residuals**2))

    return model_name, model_results, q_pred, residuals, R2, RMSE


datasets = [('Romulus', 'N2'), ('Romulus', 'O2'), ('Remus', 'N2'),('Remus', 'O2')]

fit_store = {}

fig, axes = plt.subplots(2, 2, figsize = (13, 9))
axes = axes.flatten()

for ax, (adsorbent, adsorbate) in zip(axes, datasets):

    P, q = get_isotherm(adsorbent, adsorbate)

    model_name, params, q_pred, residuals, R2, RMSE = fit_isotherm(P, q, adsorbate)

    fit_store[(adsorbent, adsorbate)] = (P, q, residuals)

    P_fit = np.geomspace(min(P), max(P), 200)

    if adsorbate == 'N2':
        q_fit = sips_isotherm(P_fit, params['qm'], params['Ks'], params['ns'])
        results = (
            f"$q_m$ = {params['qm']:.4f} mol/kg\n"
            f"$K_s$ = {params['Ks']:.3e} Pa$^{{-1}}$\n"
            f"$n_s$ = {params['ns']:.4f}\n"
            f"$R^2$ = {R2:.5f}\n"
            f"RMSE = {RMSE:.4e}"
        )

    else:
        alpha = 1 / params['n']
        q_fit = freundlich_isotherm(P_fit, params['KF'], alpha)
        results = (
            f"$K_F$ = {params['KF']:.3e}\n"
            f"$n$ = {params['n']:.4f}\n"
            f"$R^2$ = {R2:.5f}\n"
            f"RMSE = {RMSE:.4e}"
        )

    ax.scatter(P, q, label = 'Experimental Data', marker = 'o', s = 35)

    ax.plot(P_fit, q_fit, label = f'{model_name} Fit', linewidth = 2)

    ax.set_xscale('log')

    ax.set_xlabel('Pressure, P [Pa]')
    ax.set_ylabel('Adsorption Loading, q [mol kg$^{-1}$]')

    ax.set_title(f'{adsorbent} - {adsorbate} ({model_name})')

    ax.grid(True, linestyle = '--', alpha = 0.5)
    ax.legend()

    ax.text(0.05, 0.95, results, transform = ax.transAxes, verticalalignment = 'top', bbox = dict(boxstyle = 'round', facecolor = 'white', alpha = 0.85))

fig.suptitle('Adsorption Isotherm Fitting: Sips (N2) and Freundlich (O2)', fontsize = 15)

plt.tight_layout()

plt.savefig('Isotherm_Fitting_All.png', dpi = 300, bbox_inches = 'tight')


fig_r, axes_r = plt.subplots(2, 2, figsize = (13, 9))
axes_r = axes_r.flatten()

for ax, (adsorbent, adsorbate) in zip(axes_r, datasets):
    P, q, residuals = fit_store[(adsorbent, adsorbate)]

    ax.scatter(P, residuals, color = 'tab:red', s = 35, label = 'Residuals')

    ax.axhline(0, color = 'black', linewidth = 1, linestyle = '--')

    ax.set_xscale('log')

    ax.set_xlabel('Pressure, P [Pa]')
    ax.set_ylabel('Residual, q observed - predicted [mol/kg]')

    ax.set_title(f'{adsorbent} - {adsorbate}')
    ax.grid(True, linestyle = '--', alpha = 0.5)

    ax.legend()

fig_r.suptitle('Isotherm Fitting Residuals', fontsize = 15)

plt.tight_layout()

plt.savefig('Isotherm_Residuals_All.png', dpi = 300, bbox_inches = 'tight')


fig_c, axes_c = plt.subplots(1, 2, figsize = (14, 6))

adsorbents = ['Romulus', 'Remus']

P_fit = np.linspace(0, 500000, 500)

for ax, adsorbent in zip(axes_c, adsorbents):

    for adsorbate in ['N2', 'O2']:

        P, q = get_isotherm(adsorbent, adsorbate)

        model_name, params, q_pred, residuals, R2, RMSE = fit_isotherm(P, q, adsorbate)

        if adsorbate == 'N2':

            q_fit = sips_isotherm(P_fit, params['qm'], params['Ks'], params['ns'])

        else:
            alpha = 1 / params['n']

            q_fit = freundlich_isotherm(P_fit, params['KF'], alpha)

        ax.plot(P_fit / 1000, q_fit, linewidth = 2, label = f'{adsorbate} ({model_name})')

    ax.set_xlabel('Pressure [kPa]')
    ax.set_ylabel('Adsorption Loading, q [mol kg$^{-1}$]')

    ax.set_title(f'{adsorbent}: N2 vs O2 Adsorption')

    ax.set_xlim(0, 500)
    ax.set_ylim(bottom = 0)

    ax.grid(True, linestyle = '--', alpha = 0.5)
    ax.legend()

fig_c.suptitle('Comparison of N2 and O2 Adsorption on Romulus and Remus', fontsize=15)

plt.tight_layout()

plt.savefig('Gas_Adsorption_Comparison.png', dpi=300, bbox_inches='tight')
