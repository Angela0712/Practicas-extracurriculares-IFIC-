import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# PI PI MADRID: traducción directa + uso de los datos del .nb
# ============================================================
# Este script:
#   1) implementa las funciones del bloque P-wave del notebook
#   2) lee el archivo PiPi_Madrid.nb
#   3) extrae los puntos experimentales que están DENTRO del notebook
#      a partir de las barras de error de DeltaExp[0] y DeltaExp[1]
#   4) hace los plots
#
# Pensado para VS Code.
# ============================================================

# -----------------------------
# Constantes
# -----------------------------
mpi = 0.13957
mK = 0.493677
Mrho = 0.77526
LamPhShift = 1.42

NOTEBOOK = Path(r"C:\Users\angel\OneDrive\Escritorio\4º FÍSICA\Prácticas IFIC\Códigos\pipi_madrid_con_datos.py")

# -----------------------------
# Funciones auxiliares
# -----------------------------
def ArcCot(x):
    return np.arctan(1.0 / x)


def deg(x):
    return 180.0 * x / np.pi


# -----------------------------
# delta1[1][s]
# -----------------------------
def delta1(s):
    s0 = 1.05**2
    B0 = 1.043
    B1 = 0.19

    if s < 4 * mpi**2:
        return 0.0

    if np.isclose(s, 4 * mpi**2):
        return 1.8133289890064535 * (s - 4 * mpi**2) ** (3 / 2)

    if 4 * mpi**2 < s <= 4 * mK**2:
        k1 = np.sqrt(s / 4 - mpi**2)
        w = (np.sqrt(s) - np.sqrt(max(0.0, s0 - s))) / (np.sqrt(s) + np.sqrt(max(0.0, s0 - s)))
        temp = (np.sqrt(s) / (2 * k1**3)) * (Mrho**2 - s) * (
            2 * mpi**3 / (Mrho**2 * np.sqrt(s)) + B0 + B1 * w
        )
        if temp >= 0:
            return ArcCot(temp)
        else:
            return ArcCot(temp) + np.pi

    if s > 4 * mK**2:
        return 0.0

    return 0.0


# -----------------------------
# delta2[1][s]
# -----------------------------
def delta2(s):
    lam1 = 1.39
    lam2 = -1.70
    lam0 = delta1(4 * mK**2)

    if 4 * mK**2 < s <= 1.420**2:
        x = np.sqrt(s / (4 * mK**2)) - 1
        return lam0 + lam1 * x + lam2 * x**2

    return 0.0


# -----------------------------
# eta[1][s]
# -----------------------------
def eta(s):
    eps1 = 0.00
    eps2 = 0.07

    if 4 * mpi**2 < s <= 4 * mK**2:
        return 1.0

    if 4 * mK**2 < s <= 1.420**2:
        return 1 - eps1 * np.sqrt(1 - 4 * mK**2 / s) - eps2 * (1 - 4 * mK**2 / s)

    return 0.0


# -----------------------------
# delta[1][s]
# -----------------------------
def delta(s):
    return delta1(s) + delta2(s)


# -----------------------------
# delta[J][s]
# -----------------------------
def deltaJ(J, s):
    if J == 1:
        return delta(s)
    raise ValueError('Solo está implementado J = 1 en esta traducción.')


# -----------------------------
# deltaFinal[J][s]
# -----------------------------
def deltaFinal(J, s, hD=1e-4):
    if J == 0:
        nJ = 2
    elif J == 1:
        nJ = 1
    else:
        raise ValueError('J debe ser 0 o 1')

    Der = (deltaJ(J, LamPhShift**2 + hD) - deltaJ(J, LamPhShift**2 - hD)) / (2 * hD)
    a = 3 * (nJ * np.pi - deltaJ(J, LamPhShift**2)) ** 2 / (2 * LamPhShift**2 * Der)
    b = -1 + 3 * (nJ * np.pi - deltaJ(J, LamPhShift**2)) / (2 * LamPhShift**2 * Der)

    if s <= LamPhShift**2:
        return deltaJ(J, s)
    else:
        return nJ * np.pi - a / (b + (s / LamPhShift**2) ** (3 / 2))


# ============================================================
# EXTRACCIÓN DE LOS DATOS EXPERIMENTALES DESDE EL NOTEBOOK
# ============================================================

def _section(text, start_tag, end_tag=None):
    i = text.find(start_tag)
    if i == -1:
        raise ValueError(f'No encontré {start_tag!r} en el notebook')
    if end_tag is None:
        return text[i:]
    j = text.find(end_tag, i + len(start_tag))
    if j == -1:
        return text[i:]
    return text[i:j]


def _extract_errorbar_points(section_text):
    # Busca líneas verticales del tipo:
    # Line[{{x, y_top}, {x, y_bottom}}]  o  LineBox[{{x, y_top}, {x, y_bottom}}]
    pattern = re.compile(
        r'Line(?:Box)?\[\{\{([0-9]+(?:\.[0-9]+)?),\s*([0-9]+(?:\.[0-9]+)?(?:`)?(?:[0-9]*)?)\},\s*\{\1,\s*([0-9]+(?:\.[0-9]+)?(?:`)?(?:[0-9]*)?)\}\}\]'
    )

    xs = []
    ys = []
    yerrs = []

    for x_str, y1_str, y2_str in pattern.findall(section_text):
        y1 = float(y1_str.replace('`', ''))
        y2 = float(y2_str.replace('`', ''))
        x = float(x_str)
        y = 0.5 * (y1 + y2)
        yerr = 0.5 * abs(y1 - y2)
        xs.append(x)
        ys.append(y)
        yerrs.append(yerr)

    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    yerrs = np.array(yerrs, dtype=float)

    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    yerrs = yerrs[order]

    # El notebook repite la geometría de los topes horizontales; aquí nos quedamos
    # solo con una entrada por barra vertical exacta.
    uniq = []
    seen = set()
    for x, y, ye in zip(xs, ys, yerrs):
        key = (round(x, 12), round(y, 12), round(ye, 12))
        if key not in seen:
            seen.add(key)
            uniq.append((x, y, ye))

    xs = np.array([u[0] for u in uniq], dtype=float)
    ys = np.array([u[1] for u in uniq], dtype=float)
    yerrs = np.array([u[2] for u in uniq], dtype=float)
    return xs, ys, yerrs


def load_notebook_data(nb_path=NOTEBOOK):
    text = Path(nb_path).read_text(encoding='utf-8', errors='ignore')

    sec0 = _section(text, 'DeltaExp[0]=', 'DeltaExp[1]=')
    sec1 = _section(text, 'DeltaExp[1]=', '(* Smoothly extrapolated phase shifts')

    x0, y0, e0 = _extract_errorbar_points(sec0)
    x1, y1, e1 = _extract_errorbar_points(sec1)

    return {
        'DeltaExp0': {'x': x0, 'y': y0, 'yerr': e0},
        'DeltaExp1': {'x': x1, 'y': y1, 'yerr': e1},
    }


# ============================================================
# PLOTS
# ============================================================

def plot_pwave_with_notebook_data():
    data = load_notebook_data()
    x = np.linspace(2 * mpi, 1.4, 900)
    y_delta = np.array([deg(delta(i**2)) for i in x])
    y_delta_final = np.array([deg(deltaFinal(1, i**2)) for i in x])

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        data['DeltaExp1']['x'],
        data['DeltaExp1']['y'],
        yerr=data['DeltaExp1']['yerr'],
        fmt='o',
        ms=4,
        capsize=2,
        label='DeltaExp[1] extraído del .nb'
    )
    plt.plot(x, y_delta, label='delta[1](s)')
    plt.plot(x, y_delta_final, label='deltaFinal[1](s)')
    plt.xlabel(r'$\sqrt{s}$ [GeV]')
    plt.ylabel(r'$\delta_1^1$ [grados]')
    plt.title('PiPi Madrid: modelo + datos internos del notebook')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()



def plot_isoscalar_data_only():
    data = load_notebook_data()
    plt.figure(figsize=(8, 5))
    plt.errorbar(
        data['DeltaExp0']['x'],
        data['DeltaExp0']['y'],
        yerr=data['DeltaExp0']['yerr'],
        fmt='o',
        ms=3,
        capsize=2,
        label='DeltaExp[0] extraído del .nb'
    )
    plt.xlabel(r'$\sqrt{s}$ [GeV]')
    plt.ylabel(r'$\delta_0^0$ [grados]')
    plt.title('Datos DeltaExp[0] extraídos del notebook')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    data = load_notebook_data()

    print('Puntos extraídos de DeltaExp[0]:', len(data['DeltaExp0']['x']))
    print('Puntos extraídos de DeltaExp[1]:', len(data['DeltaExp1']['x']))

    s = 0.8**2
    print('\nEjemplo en s = 0.8^2')
    print('delta1(s)         =', delta1(s), 'rad  =', deg(delta1(s)), 'deg')
    print('delta2(s)         =', delta2(s), 'rad  =', deg(delta2(s)), 'deg')
    print('eta(s)            =', eta(s))
    print('delta(s)          =', delta(s), 'rad  =', deg(delta(s)), 'deg')
    print('deltaFinal(1, s)  =', deltaFinal(1, s), 'rad  =', deg(deltaFinal(1, s)), 'deg')

    plot_pwave_with_notebook_data()
    plot_isoscalar_data_only()
