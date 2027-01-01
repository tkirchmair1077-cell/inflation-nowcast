"""ACM (2013) three-step estimator, K=5 PCs. Spec PHASE0_SPEC.md section 4.
Units: yields continuously compounded, in PERCENT per year. Log prices p(n) = -(n/12)*y/100, n in months.
Estimation on month-end curves (expanding window up to origin t); fitted values from factors of any day projected on the month-end PCA."""
import numpy as np

K = 5

def acm_estimate(Y_me, Y_all, mats_months):
    """Y_me: (T, N) month-end yields 1..120 months (percent), rows up to and including t.
    Y_all: (D, N) yields (percent) for the days at which fitted values are wanted (dated <= t).
    Returns dict with fitted, rn (expected path), tp for each row of Y_all, maturities mats_months, plus params."""
    T, N = Y_me.shape
    mu = Y_me.mean(axis=0)
    Yc = Y_me - mu
    U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    V = Vt[:K].T.copy()                      # N x K loadings
    # sign rules: PC1 loading on 120m positive; PCj: loading with largest abs value positive
    if V[np.where(mats_months == 120)[0][0], 0] < 0:
        V[:, 0] *= -1
    for j in range(1, K):
        if V[np.argmax(np.abs(V[:, j])), j] < 0:
            V[:, j] *= -1
    X = Yc @ V                               # T x K month-end factors
    # VAR(1) with intercept on monthly factors
    X0 = X[:-1]; X1 = X[1:]
    Z = np.column_stack([np.ones(T - 1), X0])
    coef, *_ = np.linalg.lstsq(Z, X1, rcond=None)
    mu_v = coef[0]; Phi = coef[1:].T
    v = X1 - Z @ coef                        # (T-1) x K innovations
    Sigma = v.T @ v / (T - 1)
    # monthly log excess returns for n = 2..120: rx_{t+1}^n = p_{t+1}^{n-1} - p_t^n - r_t
    mats = np.asarray(mats_months)
    P = -(mats[None, :] / 12.0) * Y_me / 100.0     # log prices, columns n=1..120
    r_short = -P[:, 0]                              # one-month log risk-free return
    # rx for maturity n (index n-1) from t to t+1 uses p_{t+1} at maturity n-1 (index n-2)
    rx = P[1:, :-1] - P[:-1, 1:] - r_short[:-1, None]   # columns correspond to n=2..120
    # regress rx on [1, v, X_t]
    Zr = np.column_stack([np.ones(T - 1), v, X0])
    cr, *_ = np.linalg.lstsq(Zr, rx, rcond=None)
    a = cr[0]; beta = cr[1:1 + K].T; c = cr[1 + K:].T   # beta: (N-1) x K
    E = rx - Zr @ cr
    sig2 = (E ** 2).sum() / E.size
    # prices of risk
    Bstar = np.einsum('ik,il->ikl', beta, beta).reshape(beta.shape[0], K * K)
    adj = a + 0.5 * (Bstar @ Sigma.reshape(-1) + sig2)
    bb = np.linalg.pinv(beta.T @ beta)
    lam0 = bb @ beta.T @ adj
    lam1 = bb @ beta.T @ c
    # short-rate equation: monthly short rate on factors
    Zs = np.column_stack([np.ones(T), X])
    cs, *_ = np.linalg.lstsq(Zs, r_short, rcond=None)
    delta0 = cs[0]; delta1 = cs[1:]
    # recursions
    nmax = int(mats.max())
    A = np.zeros(nmax + 1); B = np.zeros((nmax + 1, K))
    Ar = np.zeros(nmax + 1); Br = np.zeros((nmax + 1, K))
    A[1] = -delta0; B[1] = -delta1
    Ar[1] = -delta0; Br[1] = -delta1
    for n in range(1, nmax):
        A[n + 1] = A[n] + B[n] @ (mu_v - lam0) + 0.5 * (B[n] @ Sigma @ B[n] + sig2) - delta0
        B[n + 1] = B[n] @ (Phi - lam1) - delta1
        Ar[n + 1] = Ar[n] + Br[n] @ mu_v + 0.5 * (Br[n] @ Sigma @ Br[n] + sig2) - delta0
        Br[n + 1] = Br[n] @ Phi - delta1
    Xd = (Y_all - mu) @ V
    fit = np.column_stack([-(12.0 / n) * (A[n] + Xd @ B[n]) * 100.0 for n in mats])
    rn = np.column_stack([-(12.0 / n) * (Ar[n] + Xd @ Br[n]) * 100.0 for n in mats])
    return dict(fitted=fit, rn=rn, tp=fit - rn, V=V, mu=mu, Phi=Phi, lam0=lam0, lam1=lam1, T=T)
