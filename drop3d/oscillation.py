"""Oscillating pendant drop: dilatational modulus from a frame series.

The axisymmetric Young-Laplace fit does **not** change here.  Each frame is
still an axisymmetric pendant drop, so the same solver runs frame by frame to
give ``gamma(t)`` and ``A(t)``; what is new is the time-domain analysis of those
two series.  This module is that analysis, and nothing else -- it takes the
per-frame series as arrays and never touches an image.

The model
---------
A small sinusoidal area perturbation and the resulting tension response, plus a
linear drift on each series:

    A      = A0 + Aa * sin(omega t + phi_ins) + kA * (t - t_ref)
    gamma  = g0 + ga * sin(omega t + delta + phi_ins) + kg * (t - t_ref)

    E*  = E' + i E''          E  = ga / (Aa / A0)
    E'  = E cos(delta)        E'' = E sin(delta)          eta_d = E'' / omega

``A0, Aa, g0, ga`` are constrained positive and the two phases are bounded to
``[0, 2*pi]``, exactly as in the source treatment.

``kA`` and ``kg`` are nuisance slopes: over a long record, slow evaporation,
creep of the contact line or thermal drift add a trend that a pure sinusoid can
only absorb by distorting its amplitude and phase, which are exactly the two
numbers the modulus is built from.  Carrying the trend as its own linear term
leaves the sinusoid responsible for the oscillation alone, so ``Aa``, ``ga``,
``delta`` and ``E`` keep the meaning the source gives them.  The drift is **not**
part of the modulus: ``E`` is still ``ga / (Aa / A0)`` with the sine amplitudes
only.  A slope that is physically expected (the drop really is shrinking) is
reported as ``area_drift``/``gamma_drift`` rather than discarded.

``t_ref`` is the midpoint of the observed time span, and the drift is written as
``t - t_ref`` rather than ``t`` on purpose: a ramp anchored at ``t = 0`` is
nearly collinear with the constant term, so ``A0`` and ``kA`` would trade off
against each other and both standard errors would be meaningless (condition
number of the design matrix ~6 instead of ~2 for a five-cycle record).  The
sinusoid keeps ``omega t`` so ``A0``, ``g0`` and the phases retain their previous
meaning and a drift-free record fits exactly as before.

Drive frequency
The report's recommendation is followed: the drive frequency is a property of
the instrument and must be supplied as ``frequency_hz``.  Estimating it from an
FFT peak of the data is a separate, **opt-in** choice
(``estimate_frequency=True``), and refining it as a free parameter is a third,
independent choice (``fit_frequency=True``).  Without ``frequency_hz`` and
without the opt-in the fit refuses instead of quietly running an FFT, because an
estimated peak is not a measured drive frequency and the result carries
``frequency_source`` so the two can never be confused downstream.

Why ``phi_ins`` is in the model at all
--------------------------------------
**Instrumental phase lag is the dominant timing error in oscillating-drop work,
and leaving it out inverts the sign of the fitted amplitudes.**  In the source
measurement the raw data showed a lag from a pure sinusoid, and fitting the
unmodified equations produced *negative* fitted amplitudes ``Aa`` and ``ga``.

That is not a cosmetic problem: a negative ``ga`` gives a negative ``E`` and
therefore a negative modulus, which is physically meaningless, and the failure
is silent -- the fit converges and returns numbers.

So the instrument lag is a **fitted parameter shared by both series**, not an
assumption.  It is shared because the area and the tension are both read from
the same frames through the same instrument chain; only the drop's own
viscoelastic lag ``delta`` distinguishes them.  Setting
``fit_instrument_lag=False`` reproduces the unmodified equations, which is kept
so the failure can be demonstrated rather than asserted -- see
``tests/test_oscillation.py``.

Provenance
----------
Hossain, Kamran, Tavakkoli & Khan, *J. Phys. Mater.* **6** (2023) 045009,
doi:10.1088/2515-7639/acf78c (PMC10594230) -- the full equation set, the
instrument-lag correction, and the constraint scheme.

Reported operating point: 1 Hz drive, volume amplitude 5 uL, drop volume
5-10 uL, ~750 frames per cycle.  The theory explicitly assumes ``Aa`` is small.

Not implemented
---------------
The upper frequency limit of the method.  A paper exists on it (Cagna et al.,
"Limits of oscillation frequencies in drop and bubble shape tensiometry") but
its numeric limit was not obtained during the research phase, so no cutoff is
quoted here.  A dedicated source is also open on whether the *ratio* of frame
rate to oscillation frequency has a required minimum: the literature figure of
~750 frames per cycle is a camera specification, not a stated requirement.  The
requirement is therefore measured on synthetic sinusoids in this repo rather
than asserted -- see :func:`frames_per_cycle_note`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .uncertainty import _hac_sandwich_multichannel

__all__ = ['OscillationResult', 'fit_oscillation', 'dilational_modulus',
           'frames_per_cycle_note', 'synthesise_oscillation']

#: Angular frequency is 2*pi*f, and the drive frequency in Hz is what an
#: instrument actually reports.
TWO_PI = 2.0 * math.pi


@dataclass
class OscillationResult:
    ok: bool = False
    error: str | None = None

    #: mean and amplitude of the area series
    area_mean: float | None = None
    area_amplitude: float | None = None
    #: mean and amplitude of the tension series
    gamma_mean: float | None = None
    gamma_amplitude: float | None = None

    #: the drop's own phase lag, i.e. the viscoelastic one
    delta_deg: float | None = None
    #: the instrument/chain lag, shared by both series
    instrument_lag_deg: float | None = None
    frequency_hz: float | None = None
    #: where ``frequency_hz`` came from: 'instrument', 'estimated',
    #: 'fitted_from_instrument' or 'fitted_from_estimate'.  An estimate is never
    #: labelled as a measured drive frequency.
    frequency_source: str | None = None

    #: linear drift rates, in area units per second and mN/m per second, about
    #: ``drift_reference_s``.  They are nuisance terms, not part of the modulus.
    area_drift: float | None = None
    gamma_drift: float | None = None
    drift_reference_s: float | None = None

    #: relative area amplitude, Aa / A0
    area_amplitude_ratio: float | None = None
    #: E = ga / (Aa/A0), and its decomposition
    modulus: float | None = None
    storage: float | None = None
    loss: float | None = None
    loss_tangent: float | None = None
    dilational_viscosity: float | None = None

    #: standard errors, from the autocorrelation-consistent sandwich
    std: dict = field(default_factory=dict)

    rms_area: float | None = None
    rms_gamma: float | None = None
    n_points: int = 0
    n_cycles: float | None = None
    frames_per_cycle: float | None = None
    #: Diagnostics for the joint multi-response HAC covariance.  ``n_points``
    #: counts timestamps; scalar residuals are ``n_responses * n_points``.
    residual_dof: int | None = None
    hac_bandwidth_timepoints: int | None = None
    hac_n_observations: int | None = None
    fitted_instrument_lag: bool = True
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'ok': self.ok, 'error': self.error,
            'area_mean': self.area_mean, 'area_amplitude': self.area_amplitude,
            'gamma_mean': self.gamma_mean,
            'gamma_amplitude': self.gamma_amplitude,
            'delta_deg': self.delta_deg,
            'instrument_lag_deg': self.instrument_lag_deg,
            'frequency_hz': self.frequency_hz,
            'frequency_source': self.frequency_source,
            'area_drift': self.area_drift,
            'gamma_drift': self.gamma_drift,
            'drift_reference_s': self.drift_reference_s,
            'area_amplitude_ratio': self.area_amplitude_ratio,
            'modulus': self.modulus, 'storage': self.storage,
            'loss': self.loss, 'loss_tangent': self.loss_tangent,
            'dilational_viscosity': self.dilational_viscosity,
            'std': dict(self.std),
            'rms_area': self.rms_area, 'rms_gamma': self.rms_gamma,
            'n_points': self.n_points, 'n_cycles': self.n_cycles,
            'frames_per_cycle': self.frames_per_cycle,
            'residual_dof': self.residual_dof,
            'hac_bandwidth_timepoints': self.hac_bandwidth_timepoints,
            'hac_n_observations': self.hac_n_observations,
            'fitted_instrument_lag': self.fitted_instrument_lag,
            'warnings': list(self.warnings),
        }


def dilational_modulus(gamma_amplitude: float, area_amplitude: float,
                       area_mean: float, delta_rad: float,
                       omega: float) -> dict:
    """Complex dilatational modulus and its decomposition.

        E  = ga / (Aa / A0)
        E' = E cos(delta)      (storage, elastic)
        E'' = E sin(delta)     (loss, viscous)
        eta_d = E'' / omega

    **The amplitude convention matters.**  ``area_amplitude`` is the amplitude
    of the sinusoid, i.e. half the peak-to-peak excursion, not the peak-to-peak
    value itself.  Published moduli differ by a factor of two between these two
    conventions, so a value compared against the literature without checking
    which one the source used is not comparable.  This function follows the
    source's ``dA = Aa sin(omega t)``, where ``Aa`` is the amplitude.
    """
    if area_mean <= 0:
        raise ValueError('mean area must be positive')
    if area_amplitude < 0 or gamma_amplitude < 0:
        raise ValueError('amplitudes must be non-negative')
    ratio = area_amplitude / area_mean
    if ratio <= 0:
        # No area modulation means E is undefined, not infinite.  Returning a
        # huge number here would look like a very stiff interface.
        return {'ok': False, 'error': 'the area amplitude is zero or negative, '
                                      'so the dilatational modulus is undefined',
                'modulus': None, 'storage': None, 'loss': None,
                'loss_tangent': None, 'dilational_viscosity': None,
                'area_amplitude_ratio': ratio}
    modulus = gamma_amplitude / ratio
    storage = modulus * math.cos(delta_rad)
    loss = modulus * math.sin(delta_rad)
    return {
        'ok': True, 'error': None,
        'area_amplitude_ratio': ratio,
        'modulus': float(modulus),
        'storage': float(storage),
        'loss': float(loss),
        'loss_tangent': float(loss / storage) if storage else None,
        'dilational_viscosity': (float(loss / omega) if omega else None),
    }


def synthesise_oscillation(frequency_hz: float = 1.0, n_cycles: float = 5.0,
                           samples_per_cycle: float = 200.0,
                           area_mean: float = 20.0, area_amplitude: float = 0.5,
                           gamma_mean: float = 72.0, gamma_amplitude: float = 0.4,
                           delta_deg: float = 20.0,
                           instrument_lag_deg: float = 0.0,
                           area_drift_per_s: float = 0.0,
                           gamma_drift_per_s: float = 0.0,
                           noise_area: float = 0.0, noise_gamma: float = 0.0,
                           seed: int = 0) -> tuple:
    """Generate ``(t, area, gamma)`` for a synthetic oscillating drop.

    The forward model of :func:`fit_oscillation`, so a round trip tests the
    fitting rather than the data.  ``instrument_lag_deg`` injects the
    instrument phase lag that the fit is supposed to recover, and
    ``area_drift_per_s``/``gamma_drift_per_s`` inject the linear trend as
    ``drift * (t - t_ref)``, with ``t_ref`` the midpoint of the record -- the
    same centring the fit uses, so the two slopes are the same number and a
    round trip can be asserted directly.
    """
    n = int(round(n_cycles * samples_per_cycle))
    t = np.arange(n, dtype=float) / (frequency_hz * samples_per_cycle)
    t_ref = 0.5 * (float(t[0]) + float(t[-1])) if n else 0.0
    omega = TWO_PI * frequency_hz
    phi_ins = math.radians(instrument_lag_deg)
    delta = math.radians(delta_deg)
    area = (area_mean + area_amplitude * np.sin(omega * t + phi_ins)
            + area_drift_per_s * (t - t_ref))
    gamma = (gamma_mean + gamma_amplitude * np.sin(omega * t + delta + phi_ins)
             + gamma_drift_per_s * (t - t_ref))
    if noise_area or noise_gamma:
        rng = np.random.default_rng(seed)
        if noise_area:
            area = area + rng.normal(0.0, noise_area, area.shape)
        if noise_gamma:
            gamma = gamma + rng.normal(0.0, noise_gamma, gamma.shape)
    return t, area, gamma


def _estimate_frequency(t: np.ndarray, signal: np.ndarray) -> float | None:
    """Dominant angular frequency of ``signal`` by FFT peak, Hann-windowed.

    Reached only when the caller explicitly opts in with
    ``estimate_frequency=True``: an FFT peak is an estimate of the drive
    frequency, not a measurement of it, and the instrument's reported frequency
    is the better input.  A linear trend broadens the peak but does not move it,
    because the windowed trend contributes at zero frequency.
    """
    n = signal.size
    if n < 8:
        return None
    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        return None
    w = signal - signal.mean()
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(w * win))
    freqs = np.fft.rfftfreq(n, d=dt)
    if spec.size < 2:
        return None
    k = int(np.argmax(spec[1:])) + 1
    return float(TWO_PI * freqs[k])


def frames_per_cycle_note(frames_per_cycle: float) -> dict:
    """Whether the sampling rate is adequate, and on what basis.

    The literature figures here are a 750 fps camera at a 1 Hz drive, i.e. about
    750 frames per cycle, plus an engineering rule of >= 100 frames per cycle.
    **No source states a required minimum ratio**, so this function reports the
    comparison and labels it as an engineering rule rather than dressing it up
    as a literature requirement.

    The actual accuracy cost of sampling sparsely is measured on synthetic
    sinusoids in ``tests/test_oscillation.py`` rather than assumed here.
    """
    ok = frames_per_cycle >= 100.0
    return {
        'frames_per_cycle': float(frames_per_cycle),
        'adequate_by_engineering_rule': bool(ok),
        'provenance': 'engineering rule (>= 100 frames/cycle); no published '
                      'minimum ratio was found',
        'warning': (None if ok else
                    f'only {frames_per_cycle:.1f} frames per oscillation cycle. '
                    f'The literature operating point is ~750 and the working '
                    f'rule is >= 100; below that the amplitude and especially '
                    f'the phase become unreliable, and the phase is what the '
                    f'modulus decomposition depends on.'),
    }


def _parameter_spec(area_scale: float, gamma_scale: float,
                    fit_frequency: bool) -> list:
    """The parameter layout of :func:`fit_oscillation`, in Jacobian order.

    Returns ``(name, scale, is_angle)`` triples.  This is the **only** place the
    order is written down: the initial guess, the bounds, the model unpacking and
    the covariance indexing all follow it, so adding a parameter cannot leave the
    standard-error names shifted by one, which would attach every error bar to
    the wrong quantity without any visible failure.

    ``scale`` converts a standard error from the internally scaled problem back
    to physical units; ``is_angle`` marks a parameter whose internal unit is
    radians and whose reported unit is degrees.  The free-frequency parameter is
    appended last, in rad/s, and reported in Hz.
    """
    spec = [
        ('area_mean', area_scale, False),
        ('area_amplitude', area_scale, False),
        ('gamma_mean', gamma_scale, False),
        ('gamma_amplitude', gamma_scale, False),
        ('instrument_lag', 1.0, True),
        ('delta', 1.0, True),
        ('area_drift', area_scale, False),
        ('gamma_drift', gamma_scale, False),
    ]
    if fit_frequency:
        spec.append(('frequency_hz', 1.0 / TWO_PI, False))
    return spec


def fit_oscillation(t, area, gamma, *, frequency_hz: float | None = None,
                    estimate_frequency: bool = False,
                    fit_instrument_lag: bool = True,
                    fit_frequency: bool = False,
                    weights: tuple | None = None) -> OscillationResult:
    """Fit the sinusoid model to a per-frame ``(t, area, gamma)`` series.

    ``t`` in seconds, ``area`` in whatever consistent unit the caller uses
    (mm^2 or px^2 are both fine -- only the *ratio* ``Aa/A0`` enters the
    modulus), ``gamma`` in mN/m.

    **The drive frequency is required.**  It is a property of the instrument and
    is passed as ``frequency_hz``.  There are two further, independent opt-ins:

    ``estimate_frequency=True``
        No ``frequency_hz`` is given, so the FFT peak of the area series is used
        as the frequency.  The result is flagged ``frequency_source='estimated'``
        and warned about: a peak in the data is not a measured drive frequency.
    ``fit_frequency=True``
        The frequency is refined as a free parameter, seeded by ``frequency_hz``
        or -- only if ``estimate_frequency`` is also set -- by that FFT peak.
        Without either seed this is refused rather than silently initialised
        from an FFT.

    With neither ``frequency_hz`` nor ``estimate_frequency`` the fit refuses and
    says so.  It does not fall back to an FFT: an estimated frequency can trade
    off against the fitted phases, and a value that looks measured but is not
    is worse than a refusal.

    ``frequency_source`` in the result records which of those happened, so an
    estimate can never be read downstream as an instrument setting.

    Each series also carries a linear drift term, centred on the midpoint of the
    record.  It is a nuisance parameter: ``area_amplitude``, ``gamma_amplitude``,
    ``delta_deg`` and every modulus field are computed from the *sine* terms
    alone, and ``area_drift``/``gamma_drift`` report the trend separately.

    The two series are fitted **jointly**, sharing one instrument lag.  That is
    the point of the exercise: fitting either series alone gives no way to
    separate the instrument's lag from the drop's own.

    Residuals are scaled by each series' own spread before fitting, because the
    area and the tension carry unrelated units and magnitudes; without it the
    fit is dominated by whichever number happens to be larger.  Parameter
    standard errors come from the autocorrelation-consistent sandwich
    (:func:`drop3d.uncertainty._hac_sandwich`), not from the naive
    errors come from the autocorrelation-consistent sandwich, which aggregates
    the two channel scores by timestamp before applying Newey-West lags; using
    the optimizer's channel-major residual vector as if it were a single time
    series would create a false discontinuity between the area and tension
    blocks. The HAC bandwidth is therefore indexed by timestamps, while the
    residual degrees of freedom count both channels minus the fitted parameters.
    """
    res = OscillationResult(fitted_instrument_lag=bool(fit_instrument_lag))

    t = np.asarray(t, dtype=float).ravel()
    area = np.asarray(area, dtype=float).ravel()
    gamma = np.asarray(gamma, dtype=float).ravel()

    if not (t.size == area.size == gamma.size):
        res.error = (f't, area and gamma must have the same length, got '
                     f'{t.size}, {area.size}, {gamma.size}')
        return res
    if t.size < 16:
        res.error = 'need at least 16 frames to fit a sinusoid'
        return res
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(area))
            and np.all(np.isfinite(gamma))):
        res.error = 'the series contain non-finite values'
        return res
    if np.any(np.diff(t) <= 0):
        res.error = 't must be strictly increasing'
        return res
    res.n_points = int(t.size)

    # --- frequency: instrument first, data only on an explicit opt-in
    omega = None
    if frequency_hz is not None:
        if not math.isfinite(float(frequency_hz)) or float(frequency_hz) <= 0:
            res.error = 'frequency_hz must be positive and finite'
            return res
        omega = TWO_PI * float(frequency_hz)
    elif not estimate_frequency:
        res.error = ('the drive frequency is required: pass frequency_hz from the '
                     'instrument. Estimating it from the area series is an '
                     'explicit opt-in (estimate_frequency=True), not a default, '
                     'because an FFT peak is not a measured drive frequency.')
        return res
    else:
        omega = _estimate_frequency(t, area)
        if omega is None or not np.isfinite(omega) or omega <= 0:
            res.error = ('could not estimate the drive frequency from the area '
                         'series; pass frequency_hz explicitly')
            return res

    # --- time origin for the drift terms: the midpoint of the record, which
    # makes the ramp orthogonal to the constant term and keeps A0/g0 (the
    # sinusoid offsets) from trading off against the slopes.
    t_ref = 0.5 * (float(t[0]) + float(t[-1]))
    tc = t - t_ref
    res.drift_reference_s = t_ref

    # --- scale each series by its own spread so the joint fit is balanced
    sa = float(np.std(area)) or 1.0
    sg = float(np.std(gamma)) or 1.0
    if weights is not None:
        sa, sg = float(weights[0]), float(weights[1])

    area_scaled = area / sa
    gamma_scaled = gamma / sg

    a0_guess = float(area.mean()) / sa
    g0_guess = float(gamma.mean()) / sg
    aa_guess = max(0.5 * float(np.ptp(area)) / sa, 1e-6)
    ga_guess = max(0.5 * float(np.ptp(gamma)) / sg, 1e-6)

    # parameters: A0, Aa, g0, ga, phi_ins, delta, kA, kg  (+ omega)
    # The order here *is* the covariance layout -- see :func:`_parameter_spec`.
    p0 = [a0_guess, aa_guess, g0_guess, ga_guess, 0.0, 0.0, 0.0, 0.0]
    lower = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -np.inf, -np.inf]
    upper = [np.inf, np.inf, np.inf, np.inf, TWO_PI, TWO_PI, np.inf, np.inf]
    if fit_frequency:
        p0.append(omega)
        lower.append(omega / 3.0)
        upper.append(omega * 3.0)

    def model_used(p):
        aa0, aamp, gg0, gamp, phi_ins, delta, adrift, gdrift = p[:8]
        w = p[8] if fit_frequency else omega
        if fit_instrument_lag:
            a_osc = aamp * np.sin(w * t + phi_ins)
            g_osc = gamp * np.sin(w * t + delta + phi_ins)
        else:
            # the unmodified equations: the instrument lag is forced to zero,
            # which is exactly the mistake the source documents
            a_osc = aamp * np.sin(w * t)
            g_osc = gamp * np.sin(w * t + delta)
        # The drift is added after the sinusoid and never multiplied into it, so
        # the amplitude and phase the modulus is built from stay sine-only.
        return aa0 + a_osc + adrift * tc, gg0 + g_osc + gdrift * tc

    def residuals(p):
        am, gm = model_used(p)
        return np.concatenate([am - area_scaled, gm - gamma_scaled])

    try:
        # Tight tolerances on purpose.  The default ftol/xtol/gtol of 1e-8 stop
        # the optimiser while the phases are still good only to ~1e-4 degrees on
        # noiseless data, which is far worse than the model itself.  The fit is
        # cheap (a few thousand points), so there is no reason to accept that.
        sol = least_squares(residuals, p0, bounds=(lower, upper), max_nfev=4000,
                            ftol=1e-14, xtol=1e-14, gtol=1e-14)
    except (ValueError, RuntimeError) as exc:
        res.error = f'the sinusoid fit failed: {exc}'
        return res

    if not np.all(np.isfinite(sol.x)):
        res.error = 'the sinusoid fit returned non-finite parameters'
        return res

    aa0, aamp, gg0, gamp, phi_ins, delta, adrift, gdrift = (
        float(v) for v in sol.x[:8])
    if fit_frequency:
        omega = float(sol.x[8])

    # --- back to physical units.  A0/g0 are the sinusoid offsets; the slopes are
    # reported separately and are not folded into them.
    res.area_mean = aa0 * sa
    res.area_amplitude = aamp * sa
    res.gamma_mean = gg0 * sg
    res.gamma_amplitude = gamp * sg
    res.area_drift = adrift * sa
    res.gamma_drift = gdrift * sg
    res.instrument_lag_deg = math.degrees(phi_ins)
    res.delta_deg = math.degrees(delta)
    res.frequency_hz = omega / TWO_PI

    if frequency_hz is not None:
        res.frequency_source = ('fitted_from_instrument' if fit_frequency
                                else 'instrument')
    else:
        res.frequency_source = ('fitted_from_estimate' if fit_frequency
                                else 'estimated')
        res.warnings.append(
            f'the drive frequency was estimated from an FFT peak of the area '
            f'series as {res.frequency_hz:.4g} Hz'
            + (' and then refined as a free parameter.' if fit_frequency
               else ' and treated as fixed.')
            + ' This is a property of this data record, not an instrument-reported '
              'drive frequency; pass frequency_hz when known.')

    am, gm = model_used(sol.x)
    res.rms_area = float(np.sqrt(np.mean((am - area_scaled) ** 2))) * sa
    res.rms_gamma = float(np.sqrt(np.mean((gm - gamma_scaled) ** 2))) * sg

    duration = float(t[-1] - t[0])
    res.n_cycles = float(duration * res.frequency_hz) if res.frequency_hz else None
    if res.n_cycles:
        res.frames_per_cycle = float(t.size / res.n_cycles)

    # --- modulus
    mod = dilational_modulus(res.gamma_amplitude, res.area_amplitude,
                            res.area_mean, delta, omega)
    if mod['ok']:
        res.area_amplitude_ratio = mod['area_amplitude_ratio']
        res.modulus = mod['modulus']
        res.storage = mod['storage']
        res.loss = mod['loss']
        res.loss_tangent = mod['loss_tangent']
        res.dilational_viscosity = mod['dilational_viscosity']
    else:
        res.warnings.append(mod['error'])

    # --- standard errors from the correlation-robust sandwich
    try:
        jac = np.asarray(sol.jac, dtype=float)
        r = np.asarray(residuals(sol.x), dtype=float)
        n_time = res.n_points
        if jac.ndim != 2 or jac.shape[0] != 2 * n_time or r.shape != (2 * n_time,):
            raise ValueError('the optimizer returned an unexpected residual/Jacobian layout')
        # least_squares residuals are channel-major: all area rows followed by
        # all gamma rows. Reshape explicitly to (response, time, parameter) and
        # let the multichannel HAC helper aggregate same-time scores correctly.
        jac_blocks = np.stack((jac[:n_time], jac[n_time:]), axis=0)
        resid_blocks = np.stack((r[:n_time], r[n_time:]), axis=0)
        cov, info = _hac_sandwich_multichannel(jac_blocks, resid_blocks)
        res.residual_dof = int(info['dof'])
        res.hac_bandwidth_timepoints = int(info['bandwidth'])
        res.hac_n_observations = int(info['n_observations'])
        if info.get('error'):
            res.warnings.append(
                'parameter standard errors could not be computed: '
                f'{info["error"]}')
        diag = np.diag(cov)
        spec = _parameter_spec(sa, sg, fit_frequency)
        if jac.shape[1] != len(spec) or diag.size != len(spec):
            # A stale fixed-length name table would silently attach each error
            # bar to the wrong parameter.  Refuse instead: names, scales, angle
            # flags and the free-frequency index all come from one source.
            res.warnings.append(
                'parameter standard errors could not be computed: the Jacobian '
                f'has {jac.shape[1]} columns but {len(spec)} parameters are named')
        else:
            for i, (nm, scale, is_angle) in enumerate(spec):
                if diag[i] > 0:
                    val = math.sqrt(float(diag[i])) * scale
                    res.std[nm] = math.degrees(val) if is_angle else val
            res.std['bandwidth'] = info.get('bandwidth')
    except (np.linalg.LinAlgError, ValueError):
        res.warnings.append('parameter standard errors could not be computed')

    # --- the failure the instrument-lag term exists to prevent
    if not fit_instrument_lag:
        res.warnings.append(
            'the instrument phase lag was NOT fitted. This model is the '
            'unmodified one, which the source reports produces negative '
            'fitted amplitudes when a real lag is present. Treat the amplitudes '
            'and the modulus decomposition as unreliable and refit with '
            'fit_instrument_lag=True.')

    if res.area_amplitude_ratio is not None and res.area_amplitude_ratio > 0.1:
        res.warnings.append(
            f'the relative area amplitude is {res.area_amplitude_ratio:.1%}. '
            f'The linearised treatment assumes a SMALL perturbation; above '
            f'roughly 10% the response is no longer linear and the modulus is '
            f'not a material property.')

    if res.n_cycles is not None and res.n_cycles < 3.0:
        res.warnings.append(
            f'only {res.n_cycles:.1f} oscillation cycles were recorded. The '
            f'source measurement used about 5 recorded peaks; fewer than ~3 '
            f'makes the amplitude and phase poorly determined.')

    if res.frames_per_cycle is not None:
        note = frames_per_cycle_note(res.frames_per_cycle)
        if note['warning']:
            res.warnings.append(note['warning'])

    res.ok = True
    return res
