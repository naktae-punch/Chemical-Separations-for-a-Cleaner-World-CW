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


L = 0.32    #m
epsilon_b = 0.32
rho_s = 990  #kg m-3
R_p = 0.001  #m

tau = 3
D_m = 7.481e-5   #m2 s-1
R = 8.314   #m3 Pa mol-1 K-1

T = 303     #K
P = 100000     #Pa
u_in = 4.864e-3  #m s-1

v_in = u_in / epsilon_b

Dp = D_m / tau

DL = 0.7 * D_m + v_in * R_p

A = (R * T * rho_s * (1 - epsilon_b) / (P * epsilon_b))

k = 15 * Dp / R_p**2


def get_fitted_parameters(adsorbent):

    parameters = {}

    for adsorbate in ['N2', 'O2']:
        P_data, q_data = get_isotherm(adsorbent, adsorbate)

        model_name, params, q_pred, residuals, R2, RMSE = fit_isotherm(P_data, q_data, adsorbate)

        parameters[adsorbate] = params
    
    return parameters


def equilibrium_loading(y_N2, y_O2, parameters):

    p_N2 = np.maximum(y_N2 * P, 0.0)
    p_O2 = np.maximum(y_O2 * P, 0.0)

    N2_params = parameters['N2']

    qm = N2_params['qm']
    Ks = N2_params['Ks']
    ns = N2_params['ns']

    q_N2_eq = (qm * (Ks * p_N2)**ns / (1 + (Ks * p_N2)**ns))

    O2_params = parameters['O2']

    KF = O2_params['KF']
    alpha = 1 / O2_params['n']

    q_O2_eq = KF * p_O2**alpha

    return q_N2_eq, q_O2_eq


def breakthrough_model(t, state, parameters, N, dz):

    y_N2 = state[0:N]
    q_N2 = state[N:2*N]

    y_O2 = state[2*N:3*N]
    q_O2 = state[3*N:4*N]

    q_N2_eq, q_O2_eq = equilibrium_loading(y_N2, y_O2, parameters)

    dq_N2_dt = k * (q_N2_eq - q_N2)
    dq_O2_dt = k * (q_O2_eq - q_O2)

    J_N2 = np.zeros(N + 1)
    J_O2 = np.zeros(N + 1)

    y_N2_feed = 1.0
    y_O2_feed = 0.0

    J_N2[0] = v_in * y_N2_feed
    J_O2[0] = v_in * y_O2_feed

    for i in range(1, N):

        grad_y_N2 = (y_N2[i] - y_N2[i - 1]) / dz
        grad_y_O2 = (y_O2[i] - y_O2[i - 1]) / dz

        y_N2_face = 0.5 * (y_N2[i] + y_N2[i - 1])
        y_O2_face = 0.5 * (y_O2[i] + y_O2[i - 1])

        J_N2[i] = (v_in * y_N2_face - DL * grad_y_N2)
        J_O2[i] = (v_in * y_O2_face - DL * grad_y_O2)

    J_N2[N] = v_in * y_N2[-1]
    J_O2[N] = v_in * y_O2[-1]

    dy_N2_dt = (-(J_N2[1:] - J_N2[:-1]) / dz - A * dq_N2_dt)
    dy_O2_dt = (-(J_O2[1:] - J_O2[:-1]) / dz - A * dq_O2_dt)

    return np.concatenate([dy_N2_dt, dq_N2_dt, dy_O2_dt, dq_O2_dt])


def run_breakthrough(adsorbent, N = 100, t_end = 1400):

    parameters = get_fitted_parameters(adsorbent)

    dz = L / N

    y_N2_initial = np.zeros(N)
    y_O2_initial = np.ones(N)

    q_N2_eq, q_O2_eq = equilibrium_loading(y_N2_initial, y_O2_initial, parameters)

    q_N2_initial = np.zeros(N)
    q_O2_initial = q_O2_eq.copy()

    initial_state = np.concatenate([y_N2_initial, q_N2_initial, y_O2_initial, q_O2_initial])

    t_eval = np.linspace(0, t_end, 1000)

    solution = solve_ivp(breakthrough_model, [0, t_end], initial_state, args = (parameters, N, dz), method = 'BDF', t_eval = t_eval)

    y_N2_out = solution.y[N - 1, :]

    return solution.t, y_N2_out, solution


def calculate_breakthrough_time(t, y_N2_out, threshold = 0.05):
    indicies = np.where(y_N2_out >= threshold)[0]

    i = indicies[0]

    if i == 0:
        return t[0]

    t1 = t[i - 1]
    t2 = t[i]

    y1 = y_N2_out[i - 1]
    y2 = y_N2_out[i]

    if y2 == y1:
        return t2

    t_break = t1 + ((threshold - y1) / (y2 - y1)) * (t2 - t1)

    return t_break

results = {}

for adsorbent in ['Romulus', 'Remus']:

    print(f'\nRunning breakthrough simulation for {adsorbent}...')

    t, y_N2_out, solution = run_breakthrough(adsorbent)

    t_break = calculate_breakthrough_time(t, y_N2_out, threshold = 0.05)

    results[adsorbent] = {
        'time': t,
        'y_N2_out': y_N2_out,
        'breakthrough_time': t_break,
        'solution': solution
    }

    print(f'{adsorbent} 5% breakthrough time = ', f'{t_break:.2f} s')




plt.figure(figsize = (10,6))

for adsorbent in ['Romulus', 'Remus']:
    
    t = results[adsorbent]['time']
    y_N2_out = results[adsorbent]['y_N2_out']
    t_break = results[adsorbent]['breakthrough_time']

    plt.plot(t, y_N2_out, linewidth = 2, label = f'{adsorbent}')

    plt.axvline(t_break, linestyle = '--', alpha = 0.6, label = f'{adsorbent} breakthrough: {t_break:.1f} s')

plt.axhline(0.05, color = 'black', linestyle = ':', label = '5% breakthrough threshold')

plt.xlabel('Time [s]')
plt.ylabel('Outlet N2 Mole Fraction')
plt.title('N2 Breakthrough Curves: Romulus vs Remus')

plt.ylim(0, 1.05)

plt.grid(True, linestyle = '--', alpha = 0.5)
plt.legend()

plt.tight_layout()

plt.savefig('Breakthrough_Curves.png', dpi = 300, bbox_inches = 'tight')



