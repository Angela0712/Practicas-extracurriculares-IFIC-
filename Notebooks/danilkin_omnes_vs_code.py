import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# ============================================================
# Danilkin_slides.pdf -> Python (VS Code)
# Dispersive approach / Omnes function / principal value integral
#
# Basado en las diapositivas:
# - Dispersion relation
# - Watson theorem: Arg F_pi^V(s) = delta(s)
# - Omnes function: Omega(s) = exp[ s/pi 1_{4m^2}^ ds' delta(s')/(s'(s'-s)) ]
# - Tangent stretching para integrar hasta infinito
# - Descomposicion del valor principal
# ============================================================

# -----------------------------
# Constantes
# -----------------------------
mpi = 0.13957
mRho = 0.77526
fpi = 0.0922
GammaRho0 = 0.1491
sth = 4.0 * mpi**2

# -----------------------------
# Funciones bsicas
# -----------------------------
def UnitStep(x):
    if np.isscalar(x):
        return 1.0 if x >= 0.0 else 0.0
    x = np.array(x, dtype=float)
    return np.where(x >= 0.0, 1.0, 0.0)


def rho(s):
    s = np.array(s, dtype=float)
    return np.sqrt(np.maximum(0.0, 1.0 - sth / s))


def sigmaPi(s):
    return rho(s)


def GammaRho(s):
    s = np.array(s, dtype=float)
    return UnitStep(s - sth) * sigmaPi(s)**3 * mRho * s / (96.0 * np.pi * fpi**2)


def FpiBW(s):
    s = np.array(s, dtype=float)
    return mRho**2 / (mRho**2 - s - 1j * mRho * GammaRho(s))


# -----------------------------
# Fase de entrada delta(s)
# -----------------------------
# Para tener "lo mismo" que en las diapositivas, hace falta una fase de entrada.
# Aqu la construimos a partir del argumento del Breit-Wigner simple,
# que adems permite comparar con tu notebook Comparacin.nb.
#
# Si quieres, luego puedes sustituir esta delta_input(s) por la de PiPi_Madrid.
# -----------------------------
def delta_input(s):
    z = FpiBW(s)
    ang = np.angle(z)
    if np.isscalar(ang):
        if ang < 0.0:
            ang = ang + np.pi
        return ang
    ang = np.array(ang, dtype=float)
    ang = np.where(ang < 0.0, ang + np.pi, ang)
    return ang


# -----------------------------
# Tangent stretching (slide 7)
# y = a + Cext tan(pi x / 2),  x in [0,1)
# dy/dx = Cext (pi/2) / cos^2(pi x/2)
# -----------------------------
def y_tan(x, a, Cext):
    return a + Cext * np.tan(0.5 * np.pi * x)


def dy_dx_tan(x, Cext):
    return Cext * 0.5 * np.pi / np.cos(0.5 * np.pi * x)**2


# -----------------------------
# Valor principal (slide 8)
# p.v. 1 ds' / s'  f(s')/(s'-s)
# = 1 ds' / s' [f(s')-f(s)]/(s'-s) + f(s)/s log(4m^2/(s-4m^2))
# para s > 4m^2
#
# y
# 1 ds' / s' f(s')/(s'-s-i eps)
# = p.v. + i pi f(s)/s
# -----------------------------
def pv_integral_subtracted(s, f, Cext=1.0):
    fs = f(s)

    def integrand_x(x):
        sp = y_tan(x, sth, Cext)
        jac = dy_dx_tan(x, Cext)

        # limite regular en sp -> s
        if abs(sp - s) < 1e-10:
            h = 1e-6 * max(1.0, abs(s))
            fp = f(s + h)
            fm = f(s - h)
            df = (fp - fm) / (2.0 * h)
            # limite de (f(sp)-f(s))/(sp-s) = f'(s)
            return (df / sp) * jac

        return ((f(sp) - fs) / (sp - s)) * jac / sp

    real_int, real_err = quad(integrand_x, 0.0, 1.0, limit=300)

    if s > sth:
        logterm = (fs / s) * np.log(sth / (s - sth))
    elif s < sth:
        logterm = (fs / s) * np.log(sth / (sth - s))
    else:
        logterm = 0.0

    return real_int + logterm


# -----------------------------
# Omnes function
# Omega(s) = exp[ s/pi * 1 ds' delta(s')/(s'(s'-s-i eps)) ]
# Si s > sth: parte imaginaria = delta(s)
# -----------------------------
def Omega(s, delta_func=delta_input, Cext=1.0):
    def f(sp):
        return delta_func(sp)

    pv = pv_integral_subtracted(s, f, Cext=Cext)

    if s > sth:

        
        imag_part = delta_func(s)
    else:
        imag_part = 0.0

    return np.exp((s / np.pi) * pv + 1j * imag_part)


# -----------------------------
# Polinomio P(s) de F_pi^V(s) = P(s) Omega(s)
# En las slides aparece P(s), sin fijar una forma concreta.
# Aqu lo dejo configurable.
# -----------------------------
def Ppoly(s, alpha=0.0):
    return 1.0 + alpha * s


def FpiOmnes(s, alpha=0.0, delta_func=delta_input, Cext=1.0):
    return Ppoly(s, alpha=alpha) * Omega(s, delta_func=delta_func, Cext=Cext)


# -----------------------------
# Clculos puntuales
# -----------------------------
def print_examples():
    s0 = 0.8**2
    print('s0 =', s0)
    print('rho(s0) =', rho(s0))
    print('GammaRho(s0) =', GammaRho(s0))
    print('FpiBW(s0) =', FpiBW(s0))
    print('delta_input(s0) [rad] =', delta_input(s0))
    print('delta_input(s0) [deg] =', delta_input(s0) * 180.0 / np.pi)
    print('Omega(s0) =', Omega(s0))
    print('|Omega(s0)|^2 =', abs(Omega(s0))**2)
    print('FpiOmnes(s0) =', FpiOmnes(s0))
    print('|FpiOmnes(s0)|^2 =', abs(FpiOmnes(s0))**2)


# -----------------------------
# Plots
# -----------------------------
def plot_delta():
    x = np.linspace(2.0 * mpi + 1e-4, 1.20, 400)
    y = np.array([delta_input(xx**2) * 180.0 / np.pi for xx in x])

    plt.figure(figsize=(8, 5))
    plt.plot(x, y)
    plt.xlabel(r'$\sqrt{s}$ [GeV]')
    plt.ylabel(r'$\delta(s)$ [deg]')
    plt.title('Input phase for Omnes representation')
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_omega_re_im():
    x = np.linspace(2.0 * mpi + 1e-4, 1.10, 220)
    Om = np.array([Omega(xx**2) for xx in x])

    plt.figure(figsize=(8, 5))
    plt.plot(x, np.real(Om), label='Re Omega(s)')
    plt.plot(x, np.imag(Om), label='Im Omega(s)')
    plt.xlabel(r'$\sqrt{s}$ [GeV]')
    plt.ylabel(r'$\Omega(s)$')
    plt.title('Omnes function')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_modsq_comparison():
    x = np.linspace(2.0 * mpi + 1e-4, 1.20, 260)
    y_bw = np.array([abs(FpiBW(xx**2))**2 for xx in x])
    y_om = np.array([abs(FpiOmnes(xx**2, alpha=0.0))**2 for xx in x])

    plt.figure(figsize=(8, 5))
    plt.plot(x, y_bw, label=r'$|F_\pi^{BW}(s)|^2$')
    plt.plot(x, y_om, label=r'$|F_\pi^{V}(s)|^2 = |\Omega(s)|^2$')
    plt.yscale('log')
    plt.xlabel(r'$\sqrt{s}$ [GeV]')
    plt.ylabel(r'$|F(s)|^2$')
    plt.title('Breit-Wigner vs Omnes')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    print_examples()
    plot_delta()
    plot_omega_re_im()
    plot_modsq_comparison()
