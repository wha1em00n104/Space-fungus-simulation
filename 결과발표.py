# ---------- 라이브러리 ----------
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ---------- 방사선 반응 모델 ----------
def g_of_D(D, M, A, KA, B, KI, n):
    """방사선 반응 함수: 저선량 활성 + 고선량 억제"""
    return max(0.0, 1.0 + M*A*D/(KA + D) - B*(D**n)/(KI**n + D**n))

def rhs(t, y, p, D, M, O2):
    """ODE: dX/dt, dS/dt, dP/dt"""
    X, S, P = y
    g = g_of_D(D, M, p['A'], p['KA'], p['B'], p['KI'], p['n'])
    mu = p['mu_max'] * (S/(p['Ks']+S)) * (O2/(p['KO2']+O2)) * g
    kd = p['kd0'] + p['gamma'] * D
    dX = (mu - kd) * X
    dS = -(1/p['Yxs']) * mu * X
    dP = p['alpha_p'] * mu * X + p['beta_p'] * X
    return [dX, dS, dP]

# ---------- 파라미터 ----------
params = {
    'mu_max': 0.25, 'Ks': 1.0, 'KO2': 0.5, 'Yxs': 0.5,
    'kd0': 0.002, 'gamma': 2e-5,
    'A': 0.12, 'KA': 0.5,
    'B': 0.15, 'KI': 10, 'n': 3,
    'alpha_p': 0.05, 'beta_p': 0.001
}

# ---------- 시뮬레이션 설정 ----------
t_span = (0, 48)
t_eval = np.linspace(*t_span, 400)
X0, S0, P0 = 0.05, 5.0, 0.0
dose_list = [0, 0.5, 5, 20]  # mGy/h
melanin_list = [0, 1]

# ---------- (1) 성장곡선 ----------
results = []
for M in melanin_list:
    for D in dose_list:
        sol = solve_ivp(rhs, t_span, [X0, S0, P0],
                        args=(params, D, M, 1.0),
                        t_eval=t_eval, method='RK45')
        results.append((D, M, sol.t, sol.y[0]))

plt.figure(figsize=(8,5))
colors = ['#0072B2', '#E69F00', '#D55E00', '#000000']
for M in melanin_list:
    for i, D in enumerate(dose_list):
        subset = [r for r in results if r[0]==D and r[1]==M][0]
        label = f"Mel{'+' if M==1 else '-'}, D={D} mGy/h"
        plt.plot(subset[2], subset[3], label=label,
                 color=colors[i], lw=2, alpha=0.8 if M==1 else 0.4)
plt.title("Growth curves X(t) under dose D and melanin presence")
plt.xlabel("Time (h)")
plt.ylabel("Biomass X (g/L)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------- (2) 히트맵 (말기 생체량) ----------
D_values = np.linspace(0, 50, 40)
O2_values = [0.3, 0.8, 1.5]
M_values = [0, 1]
X_final = np.zeros((len(M_values)*len(O2_values), len(D_values)))

row_labels = []
row = 0
for M in M_values:
    for O2 in O2_values:
        row_labels.append(f"Mel{'+' if M==1 else '-'}, O₂={O2}")
        for j, D in enumerate(D_values):
            sol = solve_ivp(rhs, t_span, [X0, S0, P0],
                            args=(params, D, M, O2),
                            t_eval=[48], method='RK45')
            X_final[row, j] = sol.y[0, -1]
        row += 1

plt.figure(figsize=(8,5))
plt.imshow(X_final, aspect='auto', origin='lower',
           extent=[D_values[0], D_values[-1], 0, len(row_labels)],
           cmap='viridis')
plt.colorbar(label="Final biomass X(48h)")
plt.yticks(np.arange(0.5, len(row_labels)+0.5, 1), row_labels)
plt.xlabel("Radiation dose rate (mGy·h⁻¹)")
plt.title("Final biomass vs dose, oxygen and melanin condition")
plt.tight_layout()
plt.show()

