import numpy as np

def rk2_heun(f_x, f_v, t0, x0, v0, tf, h):
    t_vals = np.arange(t0, tf + h, h)
    n = len(t_vals)
    x_vals = np.zeros(n)
    v_vals = np.zeros(n)
    x_vals[0], v_vals[0] = x0, v0
    for i in range(n - 1):
        t_i, x_i, v_i = t_vals[i], x_vals[i], v_vals[i]
        k1_x, k1_v = f_x(t_i, x_i, v_i), f_v(t_i, x_i, v_i)
        x_pred, v_pred = x_i + h * k1_x, v_i + h * k1_v
        k2_x, k2_v = f_x(t_i + h, x_pred, v_pred), f_v(t_i + h, x_pred, v_pred)
        x_vals[i+1] = x_i + (h / 2) * (k1_x + k2_x)
        v_vals[i+1] = v_i + (h / 2) * (k1_v + k2_v)
    return t_vals, x_vals, v_vals

def rk4(f_x, f_v, t0, x0, v0, tf, h):
    t_vals = np.arange(t0, tf + h, h)
    n = len(t_vals)
    x_vals = np.zeros(n)
    v_vals = np.zeros(n)
    x_vals[0], v_vals[0] = x0, v0
    for i in range(n - 1):
        t_i, x_i, v_i = t_vals[i], x_vals[i], v_vals[i]
        k1_x, k1_v = f_x(t_i, x_i, v_i), f_v(t_i, x_i, v_i)
        k2_x, k2_v = f_x(t_i + h/2, x_i + h/2 * k1_x, v_i + h/2 * k1_v), f_v(t_i + h/2, x_i + h/2 * k1_x, v_i + h/2 * k1_v)
        k3_x, k3_v = f_x(t_i + h/2, x_i + h/2 * k2_x, v_i + h/2 * k2_v), f_v(t_i + h/2, x_i + h/2 * k2_x, v_i + h/2 * k2_v)
        k4_x, k4_v = f_x(t_i + h, x_i + h * k3_x, v_i + h * k3_v), f_v(t_i + h, x_i + h * k3_x, v_i + h * k3_v)
        x_vals[i+1] = x_i + (h / 6) * (k1_x + 2*k2_x + 2*k3_x + k4_x)
        v_vals[i+1] = v_i + (h / 6) * (k1_v + 2*k2_v + 2*k3_v + k4_v)
    return t_vals, x_vals, v_vals
def jacobi(A, b, tol=1e-6, max_iter=100):
    n = len(b)
    x, x_new, iteraciones = np.zeros(n), np.zeros(n), []
    for k in range(max_iter):
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if i != j)
            x_new[i] = (b[i] - s) / A[i][i]
        error = np.linalg.norm(x_new - x, ord=np.inf) / (np.linalg.norm(x_new, ord=np.inf) + 1e-12)
        iteraciones.append({"iteracion": k+1, "x": x_new.tolist(), "error_relativo": error})
        if error < tol:
            return {"solucion": x_new, "iteraciones": iteraciones, "convergio": True, "iteraciones_totales": k+1}
        x = x_new.copy()
    return {"solucion": x, "iteraciones": iteraciones, "convergio": False, "iteraciones_totales": max_iter}

def gauss_seidel(A, b, tol=1e-6, max_iter=100):
    n = len(b)
    x, iteraciones = np.zeros(n), []
    for k in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            s1 = sum(A[i][j] * x[j] for j in range(i))
            s2 = sum(A[i][j] * x_old[j] for j in range(i + 1, n))
            x[i] = (b[i] - s1 - s2) / A[i][i]
        error = np.linalg.norm(x - x_old, ord=np.inf) / (np.linalg.norm(x, ord=np.inf) + 1e-12)
        iteraciones.append({"iteracion": k+1, "x": x.tolist(), "error_relativo": error})
        if error < tol:
            return {"solucion": x, "iteraciones": iteraciones, "convergio": True, "iteraciones_totales": k+1}
    return {"solucion": x, "iteraciones": iteraciones, "convergio": False, "iteraciones_totales": max_iter}

def gradiente_conjugado(A, b, tol=1e-6, max_iter=100):
    x = np.zeros_like(b, dtype=float)
    r = b - A @ x
    p = r.copy()
    rsold = np.dot(r, r)
    for k in range(max_iter):
        Ap = A @ p
        alpha = rsold / (np.dot(p, Ap) + 1e-15)
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = np.dot(r, r)
        if np.sqrt(rsnew) < tol:
            return {"solucion": x, "convergio": True, "iteraciones_totales": k+1}
        p = r + (rsnew / (rsold + 1e-15)) * p
        rsold = rsnew
    return {"solucion": x, "convergio": False, "iteraciones_totales": max_iter}
def biseccion(f, a, b, tol=1e-5, max_iter=100):
    if f(a) * f(b) >= 0:
        return None, 0, []
    iteraciones = []
    for i in range(max_iter):
        c = (a + b) / 2.0
        fc = f(c)
        error = abs(b - a) / 2.0
        iteraciones.append((i+1, c, fc, error))
        if error < tol or fc == 0:
            return c, i+1, iteraciones
        if f(a) * fc < 0: b = c
        else: a = c
    return c, max_iter, iteraciones

def newton_raphson(f, df, x0, tol=1e-5, max_iter=100):
    iteraciones, x = [], x0
    for i in range(max_iter):
        fx, dfx = f(x), df(x)
        if dfx == 0: return None, i, iteraciones
        x_new = x - fx / dfx
        error = abs(x_new - x)
        iteraciones.append((i+1, x_new, f(x_new), error))
        if error < tol: return x_new, i+1, iteraciones
        x = x_new
    return x, max_iter, iteraciones

def secante(f, x0, x1, tol=1e-5, max_iter=100):
    iteraciones = []
    for i in range(max_iter):
        fx0, fx1 = f(x0), f(x1)
        if fx1 - fx0 == 0: return None, i, iteraciones
        x_new = x1 - fx1 * (x1 - x0) / (fx1 - fx0)
        error = abs(x_new - x1)
        iteraciones.append((i+1, x_new, f(x_new), error))
        if error < tol: return x_new, i+1, iteraciones
        x0, x1 = x1, x_new
    return x1, max_iter, iteraciones
def trapecio(f, a, b, n):
    h = (b - a) / n
    suma = f(a) + f(b) + sum(2 * f(a + i*h) for i in range(1, n))
    return (h / 2) * suma

def simpson_13(f, a, b, n):
    if n % 2 != 0: n += 1
    h = (b - a) / n
    suma = f(a) + f(b)
    for i in range(1, n):
        x = a + i*h
        suma += (2 if i % 2 == 0 else 4) * f(x)
    return (h / 3) * suma

def romberg(f, a, b, n=4):
    R = np.zeros((n, n))
    h = b - a
    R[0, 0] = 0.5 * h * (f(a) + f(b))
    for i in range(1, n):
        h /= 2
        suma = sum(f(a + (2*k - 1) * h) for k in range(1, 2**(i-1) + 1))
        R[i, 0] = 0.5 * R[i-1, 0] + h * suma
        for j in range(1, i + 1):
            R[i, j] = R[i, j-1] + (R[i, j-1] - R[i-1, j-1]) / (4**j - 1)
    return R[n-1, n-1], R
def lagrange(x_puntos, y_puntos, x_eval):
    n = len(x_puntos)
    y_eval = 0.0
    for i in range(n):
        termino = y_puntos[i]
        for j in range(n):
            if i != j:
                termino *= (x_eval - x_puntos[j]) / (x_puntos[i] - x_puntos[j])
        y_eval += termino
    return y_eval

def newton_interpolacion(x_puntos, y_puntos, x_eval):
    n = len(x_puntos)
    coef = np.copy(y_puntos).astype(float)
    for j in range(1, n):
        coef[j:n] = (coef[j:n] - coef[j-1:n-1]) / (x_puntos[j:n] - x_puntos[0:n-j])
    y_eval = coef[n-1]
    for k in range(n-2, -1, -1):
        y_eval = y_eval * (x_eval - x_puntos[k]) + coef[k]
    return y_eval

def spline_cubico_natural(x, y, xi):
    n = len(x) - 1
    h = np.diff(x)
    alpha = np.zeros(n)
    for i in range(1, n):
        alpha[i] = (3/h[i]) * (y[i+1] - y[i]) - (3/h[i-1]) * (y[i] - y[i-1])
    l, mu, z = np.ones(n+1), np.zeros(n+1), np.zeros(n+1)
    for i in range(1, n):
        l[i] = 2*(x[i+1] - x[i-1]) - h[i-1]*mu[i-1]
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i-1]*z[i-1]) / l[i]
    c, b, d, a = np.zeros(n+1), np.zeros(n), np.zeros(n), y.copy()
    for j in range(n-1, -1, -1):
        c[j] = z[j] - mu[j]*c[j+1]
        b[j] = (y[j+1] - y[j])/h[j] - h[j]*(c[j+1] + 2*c[j])/3
        d[j] = (c[j+1] - c[j]) / (3*h[j])
    for i in range(n):
        if x[i] <= xi <= x[i+1]:
            dx = xi - x[i]
            return a[i] + b[i]*dx + c[i]*dx**2 + d[i]*dx**3
    return y[-1]
