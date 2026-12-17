"""Conservative, read-only GPC candidate screening and parallel tempering.

``analyze_gpc(x, y, config)`` returns arrays and dictionaries; it never writes
files. BIC is screening only. All MCMC curves and TI values are unvalidated
diagnostics, not model probabilities or accepted Bayesian area estimates.
The engine intentionally never claims validation: grid/prior sensitivity
experiments are not implemented or performed here.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, cast

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import savgol_filter


@dataclass(frozen=True)
class GPCConfig:
    """Short smoke-test defaults, not settings for scientific conclusions."""

    max_k: int = 3
    starts: int = 2
    max_nfev: int = 100
    ar_iterations: int = 5
    rho_tolerance: float = 0.002
    bic_delta: float = 10.0
    width_bounds: tuple[float, float] = (0.06, 3.0)
    sigma_factors: tuple[float, float] = (1e-4, 0.5)
    rho_bounds: tuple[float, float] = (-0.98, 0.98)
    replicas: int = 6
    beta_min: float = 1e-10
    sweeps: int = 80
    burn: int = 40
    thin: int = 2
    seeds: tuple[int, ...] = (2026, 2027)
    budget_seconds: float = 15.0

    def __post_init__(self):
        if (self.max_k < 1 or self.starts < 2 or self.max_nfev < 1
                or self.ar_iterations < 1 or self.rho_tolerance <= 0
                or not np.isfinite(self.rho_tolerance)
                or not np.isfinite(self.bic_delta) or self.bic_delta < 0):
            raise ValueError('Invalid fit settings; at least two starts are required')
        if (self.replicas < 3 or self.sweeps < 1 or not 0 <= self.burn < self.sweeps
                or self.thin < 1 or len(self.seeds) < 2 or len(set(self.seeds)) != len(self.seeds)
                or any(not isinstance(s, (int, np.integer)) or s < 0 for s in self.seeds)):
            raise ValueError('Invalid MCMC settings or independent seeds')
        if (not 0 < self.width_bounds[0] < self.width_bounds[1] < np.inf
                or not 0 < self.sigma_factors[0] < self.sigma_factors[1] < np.inf
                or not -1 < self.rho_bounds[0] < self.rho_bounds[1] < 1
                or not 0 < self.beta_min < 1
                or not np.isfinite(self.budget_seconds) or self.budget_seconds <= 0):
            raise ValueError('Invalid prior bounds, beta grid, or time budget')


class _BudgetExpired(Exception):
    pass


def _check_deadline(deadline: float) -> None:
    if perf_counter() >= deadline:
        raise _BudgetExpired


def validate_data(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 20:
        raise ValueError('x and y must be one-dimensional and have equal length >= 20')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('x and y must be finite')
    dx = np.diff(x)
    if np.any(dx <= 0) or not np.allclose(dx, dx[0], rtol=1e-4, atol=1e-10):
        raise ValueError('AR(1) requires strictly increasing, equally spaced x')
    if np.ptp(y) <= 0 or not np.isfinite(np.ptp(y)) or not np.isfinite(np.ptp(x)):
        raise ValueError('x and y must have finite nonzero ranges')
    return x, y


def parameter_bounds(x, y, k, config):
    """Prior bounds in [baseline, slope, rho, log sigma, peaks...] coordinates."""
    scale, span = np.ptp(y), np.ptp(x)
    lo = [y.min()-scale, -scale/span, config.rho_bounds[0], np.log(scale*config.sigma_factors[0])]
    hi = [y.min()+2*scale, scale/span, config.rho_bounds[1], np.log(scale*config.sigma_factors[1])]
    lo += [0., x[0], np.log(config.width_bounds[0]), np.log(config.width_bounds[0])] * k
    hi += [2*scale, x[-1], np.log(config.width_bounds[1]), np.log(config.width_bounds[1])] * k
    return np.asarray(lo), np.asarray(hi)


def one_peak(x, peak):
    """Compute each row of log-width peak parameters on x."""
    d = x[None, :] - peak[:, 1, None]
    widths = np.exp(np.where(d < 0, peak[:, 2, None], peak[:, 3, None]))
    return peak[:, 0, None] * np.exp(-0.5 * (d / widths)**2)


def components(x, state):
    peaks = one_peak(x, state[4:].reshape(-1, 4)).T
    return state[0] + state[1]*(x - x.mean()), peaks


def residuals_for_states(x, y, states):
    mean = states[:, 0, None] + states[:, 1, None]*(x-x.mean())
    for j in range((states.shape[1]-4)//4):
        mean = mean + one_peak(x, states[:, 4+4*j:8+4*j])
    return y[None, :] - mean


def loglike_from_residual(residual, rho, log_sigma):
    residual = np.asarray(residual)
    rho, log_sigma = np.asarray(rho), np.asarray(log_sigma)
    innovation = residual[..., 1:] - rho[..., None]*residual[..., :-1]
    ss = (1-rho**2)*residual[..., 0]**2 + np.sum(innovation**2, axis=-1)
    return -0.5*(residual.shape[-1]*(np.log(2*np.pi)+2*log_sigma)
                 - np.log1p(-rho**2) + ss*np.exp(-2*log_sigma))


def whiten(values, rho):
    out = np.empty_like(values)
    out[0] = np.sqrt(1-rho*rho)*values[0]
    out[1:] = values[1:] - rho*values[:-1]
    return out


def profile_nll2(residual, rho):
    z = whiten(residual, rho)
    variance = max(np.mean(z*z), np.finfo(float).tiny)
    return len(z)*(np.log(2*np.pi)+1+np.log(variance))-np.log1p(-rho*rho)


def swap_log_ratio(beta_left, beta_right, loglike_left, loglike_right):
    return (beta_left-beta_right)*(loglike_right-loglike_left)


def draw_prior(x, y, k, config, n, rng):
    lo, hi = parameter_bounds(x, y, k, config)
    states = rng.uniform(lo, hi, size=(n, len(lo)))
    states[:, 5::4] = np.sort(states[:, 5::4], axis=1)
    return states


def _ordered(state):
    state = state.copy()
    peaks = state[4:].reshape(-1, 4)
    peaks[:] = peaks[np.argsort(peaks[:, 1])]
    return state


def _initial_fit(x, y, k, previous, rng, start, config):
    scale = np.ptp(y)
    window = min(21, len(x) if len(x) % 2 else len(x)-1)
    if previous is None:
        base = np.quantile(y, 0.1)
        smooth = np.asarray(cast(Any, savgol_filter)(y, window, 3))
        centers = np.linspace(x[0], x[-1], k+2)[1:-1]
        centers[0] = x[np.argmax(smooth)]
        peaks = np.array([[max(scale/k, scale*0.02), c, np.log(0.7), np.log(1.)] for c in centers])
        state = np.r_[base, 0., 0., np.log(scale*0.05), peaks.ravel()]
    else:
        base, peaks = components(x, previous)
        rem = np.asarray(cast(Any, savgol_filter)(y-base-peaks.sum(axis=1), window, 3))
        state = np.r_[previous, max(rem.max(), scale*0.02), x[np.argmax(rem)], np.log(0.25), np.log(0.35)]
    if start:
        p = state[4:].reshape(-1, 4)
        p[:, 0] *= rng.uniform(0.7, 1.3, k)
        p[:, 1] += rng.normal(0, 0.03*np.ptp(x), k)
        p[:, 2:] += rng.normal(0, 0.25, (k, 2))
    lo, hi = parameter_bounds(x, y, k, config)
    # nextafter works even when the data's natural units are very small.
    return _ordered(np.clip(state, np.nextafter(lo, hi), np.nextafter(hi, lo)))


def _fit_jacobian(x, state):
    p = state[4:].reshape(-1, 4)
    d = x[:, None] - p[:, 1]
    left = d < 0
    width = np.exp(np.where(left, p[:, 2], p[:, 3]))
    shape = np.exp(-0.5*(d/width)**2)
    peak = p[:, 0]*shape
    jac = np.empty((len(x), 2+4*len(p)))
    jac[:, 0], jac[:, 1] = 1., x-x.mean()
    jac[:, 2::4], jac[:, 3::4] = shape, peak*d/width**2
    grad = peak*(d/width)**2
    jac[:, 4::4], jac[:, 5::4] = np.where(left, grad, 0), np.where(left, 0, grad)
    return jac


def fit_one(x, y, initial, k, config, deadline=np.inf):
    lo, hi = parameter_bounds(x, y, k, config)
    qlo, qhi = np.r_[lo[:2], lo[4:]], np.r_[hi[:2], hi[4:]]
    q = np.r_[initial[:2], initial[4:]]
    rho = np.clip(0., *config.rho_bounds)
    converged = False
    solver_success = False
    rho_success = False
    for _ in range(config.ar_iterations):
        def state_for(qvalue):
            return np.r_[qvalue[:2], rho, 0., qvalue[2:]]

        def residual(qvalue):
            _check_deadline(deadline)
            base, peaks = components(x, state_for(qvalue))
            return whiten(y-base-peaks.sum(axis=1), rho)

        def jacobian(qvalue):
            _check_deadline(deadline)
            return -whiten(_fit_jacobian(x, state_for(qvalue)), rho)

        fit = cast(Any, least_squares)(residual, q, jac=jacobian, bounds=(qlo, qhi),
                          max_nfev=config.max_nfev, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        q = fit.x
        base, peaks = components(x, state_for(q))
        res = y-base-peaks.sum(axis=1)

        def objective(r):
            _check_deadline(deadline)
            return profile_nll2(res, r)

        rfit = cast(Any, minimize_scalar)(objective, bounds=config.rho_bounds, method='bounded')
        new_rho = float(rfit.x)
        solver_success, rho_success = bool(fit.success), bool(rfit.success)
        converged = solver_success and rho_success and abs(new_rho-rho) < config.rho_tolerance
        rho = new_rho
        if converged:
            break
    nll2 = profile_nll2(res, rho)
    sigma = np.sqrt(np.mean(whiten(res, rho)**2))
    # BIC profiles sigma without prior bounds. Clip only the MCMC starting state.
    state = _ordered(np.r_[q[:2], rho, np.log(np.clip(sigma, np.exp(lo[3]), np.exp(hi[3]))), q[2:]])
    count = 4*k+4
    return {'state': state, 'rho': rho, 'nll2': nll2, 'bic': nll2+count*np.log(len(x)),
            'aic': nll2+2*count, 'converged': bool(converged),
            'solver_success': solver_success, 'rho_success': rho_success}


def select_candidates(fits, max_k, bic_delta=10.0):
    """Keep BIC candidates and converged neighbors of the best model; never claim completeness."""
    good = [(k, f['bic']) for k, f in fits.items()
            if f.get('converged', False) and np.isfinite(f.get('bic', np.nan))]
    good.sort(key=lambda item: item[1])
    chosen = [k for k, value in good if value-good[0][1] <= bic_delta] if good else []
    if len(chosen) < 2 and len(good) >= 2:
        chosen = [good[0][0], good[1][0]]
    missing_neighbors = []
    if good:
        converged_ks = {k for k, _ in good}
        for neighbor in (good[0][0] - 1, good[0][0] + 1):
            if 1 <= neighbor <= max_k:
                if neighbor in converged_ks and neighbor not in chosen:
                    chosen.append(neighbor)
                elif neighbor not in converged_ks:
                    missing_neighbors.append(neighbor)
    warnings = ['BIC screening can omit plausible models; BIC is not a final selection.']
    if missing_neighbors:
        warnings.append(f'Adjacent candidates are missing or unconverged: {missing_neighbors}.')
    if any(k in (1, max_k) for k in chosen):
        warnings.append('A candidate is at the searched K boundary; expand the range.')
    if len(good) != max_k:
        warnings.append('Some K fits are missing or unconverged; comparison is indeterminate.')
    if len(chosen) < 2:
        warnings.append('Fewer than two converged candidates; model comparison is indeterminate.')
    return chosen, warnings


def exchange_mc(x, y, k, config, betas, seed, warm_start=None, deadline=np.inf):
    """One independent run; timeout returns partial traces marked incomplete."""
    started = perf_counter()
    betas = np.asarray(betas, dtype=float)
    if (betas.ndim != 1 or len(betas) < 3 or betas[0] != 0 or betas[-1] != 1
            or not np.all(np.diff(betas) > 0)):
        raise ValueError('betas must be strictly increasing and include 0 and 1')
    rng = np.random.default_rng(seed)
    nrep = len(betas)
    lo, hi = parameter_bounds(x, y, k, config)
    states = draw_prior(x, y, k, config, nrep, rng)
    if warm_start is not None:
        for i in np.flatnonzero(betas > 0.1):
            state = np.clip(warm_start+rng.normal(size=len(lo))*(hi-lo)*0.005,
                            np.nextafter(lo, hi), np.nextafter(hi, lo))
            states[i] = _ordered(state)
    residual = residuals_for_states(x, y, states)
    ll = loglike_from_residual(residual, states[:, 2], states[:, 3])
    steps = np.broadcast_to((hi-lo)*0.02, states.shape).copy()
    adapt = np.zeros_like(states)
    local = np.zeros_like(states)
    swap_accept = np.zeros(nrep-1, dtype=int)
    swap_attempt = np.zeros(nrep-1, dtype=int)
    ids, phase = np.arange(nrep), np.zeros(nrep, dtype=int)
    trips, recorded_sweeps = 0, 0
    cold, loglikes = [], []
    completed = False
    stop_reason = None
    try:
        for sweep in range(config.sweeps):
            _check_deadline(deadline)
            for j in rng.permutation(len(lo)):
                _check_deadline(deadline)
                trial = states.copy()
                trial[:, j] += rng.normal(0, steps[:, j])
                valid = (trial[:, j] >= lo[j]) & (trial[:, j] <= hi[j])
                if j >= 4 and (j-4) % 4 == 1:
                    idx = (j-4)//4
                    if idx:
                        valid &= trial[:, j] > states[:, j-4]
                    if idx < k-1:
                        valid &= trial[:, j] < states[:, j+4]
                trial[~valid, j] = states[~valid, j]
                proposed = residual
                if j == 0:
                    proposed = residual-(trial[:, 0]-states[:, 0])[:, None]
                elif j == 1:
                    proposed = residual-(trial[:, 1]-states[:, 1])[:, None]*(x-x.mean())
                elif j >= 4:
                    start = 4+4*((j-4)//4)
                    proposed = residual+one_peak(x, states[:, start:start+4])-one_peak(x, trial[:, start:start+4])
                pll = loglike_from_residual(proposed, trial[:, 2], trial[:, 3])
                accept = valid & (np.log(rng.random(nrep)) < betas*(pll-ll))
                states[accept, j] = trial[accept, j]
                if j < 2 or j >= 4:
                    residual[accept] = proposed[accept]
                ll[accept] = pll[accept]
                if sweep < config.burn:
                    adapt[:, j] += accept
                else:
                    local[:, j] += accept
            left = np.arange(sweep % 2, nrep-1, 2)
            right = left+1
            accepted = np.log(rng.random(len(left))) < swap_log_ratio(betas[left], betas[right], ll[left], ll[right])
            a, b = left[accepted], right[accepted]
            if sweep >= config.burn:
                swap_attempt[left] += 1
                swap_accept[a] += 1
            for array in (states, residual, ll, ids):
                array[a], array[b] = array[b].copy(), array[a].copy()
            if sweep < config.burn and (sweep+1) % 50 == 0:
                steps *= np.exp(np.clip((adapt/50-0.3)*2, -0.5, 0.5))
                steps = np.clip(steps, (hi-lo)*1e-5, (hi-lo)*0.2)
                adapt[:] = 0
            if sweep >= config.burn:
                recorded_sweeps += 1
                cold_id, hot_id = ids[-1], ids[0]
                if phase[cold_id] == 2:
                    trips += 1
                phase[cold_id] = 1
                if phase[hot_id] == 1:
                    phase[hot_id] = 2
                if (sweep-config.burn) % config.thin == 0:
                    cold.append(states[-1].copy())
                    loglikes.append(ll.copy())
        completed = True
    except _BudgetExpired:
        stop_reason = 'budget_exceeded'
    except KeyboardInterrupt:
        stop_reason = 'interrupted'
    rates = np.divide(swap_accept, swap_attempt, out=np.full(nrep-1, np.nan), where=swap_attempt > 0)
    return {'seed': seed, 'initialization': 'prior' if warm_start is None else 'bic_and_prior',
            'completed': completed, 'stop_reason': stop_reason,
            'cold_samples': np.asarray(cold).reshape(-1, len(lo)),
            'loglikes': np.asarray(loglikes).reshape(-1, nrep), 'swap_rate': rates,
            'swap_attempts': swap_attempt, 'move_rate': local/max(1, recorded_sweeps),
            'recorded_sweeps': recorded_sweeps, 'round_trips': trips, 'seconds': perf_counter()-started}


def split_rhat(chains):
    m, count, d = chains.shape
    n = count//2
    if m < 2 or n < 4:
        return np.full(d, np.nan)
    split = np.concatenate((chains[:, :n], chains[:, -n:]), axis=0)
    within = split.var(axis=1, ddof=1).mean(axis=0)
    between = n*split.mean(axis=1).var(axis=0, ddof=1)
    ratio = np.full(d, np.inf)
    np.divide((n-1)/n*within+between/n, within, out=ratio, where=within > 0)
    return np.sqrt(ratio)


def rough_ess(chains):
    m, n, d = chains.shape
    if m < 2 or n < 8:
        return np.full(d, np.nan)
    centered = chains-chains.mean(axis=1, keepdims=True)
    fft = np.fft.rfft(centered, n=1 << (2*n-1).bit_length(), axis=1)
    acov = np.fft.irfft(fft*np.conj(fft), n=1 << (2*n-1).bit_length(), axis=1)[:, :n, :]
    denom = acov[:, :1, :]
    valid = np.all(denom[:, 0, :] > 0, axis=0)
    acf = np.divide(acov, denom, out=np.zeros_like(acov), where=denom > 0).mean(axis=0)
    result = np.zeros(d)
    for j in range(d):
        if valid[j]:
            total = 0.
            for lag in range(1, n-1, 2):
                pair = acf[lag, j]+acf[lag+1, j]
                if pair <= 0:
                    break
                total += pair
            result[j] = min(m*n, m*n/max(1., 1+2*total))
    return result


def areas_from_states(states, k):
    p = states[..., 4:].reshape(*states.shape[:-1], k, 4)
    return p[..., 0]*np.sqrt(np.pi/2)*(np.exp(p[..., 2])+np.exp(p[..., 3]))


def diagnose_runs(runs, k, betas):
    """Incomplete/insufficient runs yield indeterminate diagnostics, never a pass."""
    result = {'status': 'indeterminate', 'minimum_checks_passed': False,
              'split_rhat': None, 'rough_ess': None, 'ti_provisional': None,
              'reason': 'Incomplete runs or insufficient samples; no diagnostic conclusion.'}
    if len(runs) < 2 or any(not r['completed'] or len(r['cold_samples']) < 8 for r in runs):
        return result
    n = min(len(r['cold_samples']) for r in runs)
    samples = np.stack([r['cold_samples'][:n] for r in runs])
    cold_ll = np.stack([r['loglikes'][:n, -1] for r in runs])
    values = np.concatenate((samples, areas_from_states(samples, k), cold_ll[..., None]), axis=2)
    rhat, ess = split_rhat(values), rough_ess(values)
    ti = np.array([np.trapezoid(r['loglikes'].mean(axis=0), betas) for r in runs])
    rates = np.array([r['swap_rate'] for r in runs])
    checks = bool(np.isfinite(rhat).all() and np.isfinite(ess).all() and np.isfinite(ti).all()
                  and np.isfinite(rates).all() and np.all(rates > 0)
                  and all(r['round_trips'] > 0 for r in runs)
                  and np.max(rhat) < 1.05 and np.min(ess) >= 100 and np.ptp(ti) < 2)
    result.update({'status': 'minimum_checks_passed' if checks else 'needs_review',
                   'minimum_checks_passed': checks, 'split_rhat': rhat, 'rough_ess': ess,
                   'ti_provisional': ti, 'mean_loglike_by_temperature': np.stack([r['loglikes'].mean(axis=0) for r in runs]),
                   'reason': 'Basic diagnostics do not establish convergence or evidence accuracy.'})
    return result


def analyze_gpc(x, y, config=None, progress: Callable[[str], None] | None = None):
    """Screen K=1..max_k and run independent exchange MCMC for retained candidates.

    Returns ``fits``, ``candidates``, ``runs``, ``diagnostics``, ``betas``,
    ``warnings``, elapsed/budget metadata, and a permanently withheld decision.
    Each fit/run contains curve, baseline, peak and residual arrays when available.
    A time limit is checked inside optimizers and each MCMC coordinate; native
    numerical operations cannot be preempted, so it is not a hard real-time limit.
    No grid/prior sensitivity runs are performed, regardless of diagnostics.
    """
    x, y = validate_data(x, y)
    config = config or GPCConfig()
    started = perf_counter()
    deadline = started+config.budget_seconds
    emit = progress if progress is not None else lambda message: None
    rng = np.random.default_rng(config.seeds[0])
    fits, runs, diagnostics = {}, {}, {}
    previous = None
    timed_out = False
    interrupted = False
    emit(f'Screening K=1..{config.max_k}; budget {config.budget_seconds:.1f}s')
    for k in range(1, config.max_k+1):
        attempts = []
        try:
            for start in range(config.starts):
                _check_deadline(deadline)
                init = _initial_fit(x, y, k, previous, rng, start, config)
                attempts.append(fit_one(x, y, init, k, config, deadline))
        except _BudgetExpired:
            timed_out = True
        except KeyboardInterrupt:
            interrupted = True
        if attempts:
            good = [f for f in attempts if f['converged'] and np.isfinite(f['bic'])]
            # An unfinished set of starts cannot be treated as a completed fit.
            best = min(good or attempts, key=lambda f: f['nll2']).copy()
            best['attempts'] = attempts
            best['starts_completed'] = len(attempts)
            # A better unfinished optimizer is evidence that the apparent
            # converged best fit has not been reliably established.
            better_unconverged = any(not f['converged'] and f['nll2'] < best['nll2'] for f in attempts)
            best['better_unconverged_attempt'] = better_unconverged
            if len(attempts) != config.starts or better_unconverged:
                best['converged'] = False
            baseline, peaks = components(x, best['state'])
            curve = baseline+peaks.sum(axis=1)
            best.update({'baseline': baseline, 'peaks': peaks, 'curve': curve,
                         'residual': y-curve, 'innovations': whiten(y-curve, best['rho'])})
            fits[k] = best
            previous = best['state'] if best['converged'] else None
            emit(f"K={k}: BIC={best['bic']:.3f}, converged={best['converged']}")
        if timed_out or interrupted:
            break
    candidates, warnings = select_candidates(fits, config.max_k, config.bic_delta)
    betas = np.r_[0., np.geomspace(config.beta_min, 1., config.replicas-1)]
    for k in candidates:
        runs[k] = []
        if timed_out or interrupted:
            break
        for index, seed in enumerate(config.seeds):
            if perf_counter() >= deadline:
                timed_out = True
                break
            warm = fits[k]['state'] if index % 2 else None
            emit(f'K={k}: run {index+1}/{len(config.seeds)} ({"BIC/prior" if warm is not None else "prior"})')
            run = exchange_mc(x, y, k, config, betas, int(seed)+100*k, warm, deadline)
            if len(run['cold_samples']):
                idx = int(np.argmax(run['loglikes'][:, -1]))
                sample = run['cold_samples'][idx]
                baseline, peaks = components(x, sample)
                curve = baseline+peaks.sum(axis=1)
                run['representative'] = {'sample_index': idx, 'state': sample.copy(),
                                         'baseline': baseline, 'peaks': peaks, 'curve': curve,
                                         'residual': y-curve, 'label': 'UNVALIDATED maximum recorded likelihood sample'}
            else:
                run['representative'] = None
            runs[k].append(run)
            if not run['completed']:
                timed_out = run['stop_reason'] == 'budget_exceeded'
                interrupted = run['stop_reason'] == 'interrupted'
                break
        diagnostics[k] = diagnose_runs(runs[k], k, betas)
        if len(runs[k]) != len(config.seeds):
            diagnostics[k].update(status='indeterminate', minimum_checks_passed=False,
                                  reason='Not all planned independent runs completed.')
        if timed_out or interrupted:
            break
    for k in candidates:
        if k not in diagnostics:
            diagnostics[k] = {'status': 'indeterminate', 'minimum_checks_passed': False,
                              'reason': 'Run not started before budget expired.',
                              'split_rhat': None, 'rough_ess': None, 'ti_provisional': None}
            runs[k] = []
    if timed_out:
        warnings.append('Time budget exceeded; incomplete results are indeterminate.')
    if interrupted:
        warnings.append('Execution interrupted; incomplete results are indeterminate.')
    warnings.extend(['Grid and prior sensitivity experiments were not performed; final results are withheld.',
                     'Independent seeds are only a preliminary comparison; minimal diagnostics do not guarantee convergence.',
                     'TI is provisional; posterior probabilities and Bayesian area summaries are not reported.'])
    incomplete = (timed_out or interrupted or len(fits) != config.max_k
                  or any(not f['converged'] for f in fits.values())
                  or any(d['status'] == 'indeterminate' for d in diagnostics.values()))
    elapsed = perf_counter()-started
    emit(f'Finished in {elapsed:.2f}s; decision withheld')
    return {'status': 'indeterminate' if incomplete or len(candidates) < 2 else 'needs_review',
            'decision': 'withheld', 'selected_k': None, 'posterior_probabilities': None,
            'bayesian_area_summary': None, 'sensitivity_experiments_performed': False,
            'fits': fits, 'candidates': candidates, 'runs': runs, 'diagnostics': diagnostics,
            'betas': betas, 'warnings': warnings, 'elapsed_seconds': elapsed,
            'budget_seconds': config.budget_seconds, 'budget_exceeded': timed_out,
            'interrupted': interrupted,
            'x': x.copy(), 'y': y.copy()}


def main():
    """Read an explicitly supplied observation CSV, print status, write nothing."""
    from pathlib import Path
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observations', type=Path, help='CSV containing time_min and signal')
    parser.add_argument('--max-k', type=int, default=3)
    parser.add_argument('--budget-seconds', type=float, default=15.)
    args = parser.parse_args()
    if 'truth' in args.observations.name.lower():
        parser.error('A truth-parameter file is not an observation file')
    frame = pd.read_csv(args.observations, usecols=['time_min', 'signal'])
    result = analyze_gpc(frame['time_min'].to_numpy(), frame['signal'].to_numpy(),
                         GPCConfig(max_k=args.max_k, budget_seconds=args.budget_seconds), print)
    print('status:', result['status'], '| candidates:', result['candidates'], '| decision: withheld')
    for warning in result['warnings']:
        print('WARNING:', warning)


if __name__ == '__main__':
    main()
