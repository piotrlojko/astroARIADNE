"""Posterior summaries: credible intervals, the BMA mixture and log L errors.

* ``best_fit*.dat`` report each parameter's posterior peak with the shortest
  intervals holding 68.3% (1 sigma) and 99.7% (3 sigma) of the samples.
* The BMA posterior is the weight-mixture of the grids' posteriors, drawn as
  whole samples so parameter correlations survive.
* The MIST fits get sigma(log10 L) = sigma_L / (L ln 10).
"""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import erf

import astroARIADNE.fitter as fitter_mod
import astroARIADNE.star as star_mod
from astroARIADNE.fitter import Fitter
from astroARIADNE.star import Star
from astroARIADNE.utils import (credibility_interval_hdr, estimate_pdf,
                                hdr_interval, out_filler)

ONE_SIGMA = erf(1 / np.sqrt(2))


def test_hdr_interval_of_a_gaussian_is_mean_pm_sigma():
    x = np.random.default_rng(1).normal(0, 1, 200_000)
    best, lo, hi = hdr_interval(x, 1)
    # width is precise; where the shortest interval sits jitters by
    # ~0.02 sigma (the width barely changes near the centre)
    assert hi - lo == pytest.approx(2, abs=0.02)
    assert (lo, hi) == pytest.approx((-1, 1), abs=0.05)
    assert best == pytest.approx(0, abs=0.05)
    _, lo3, hi3 = hdr_interval(x, 3)
    # few samples lie beyond 3 sigma, so its ends are noisier
    assert hi3 - lo3 == pytest.approx(6, abs=0.15)
    assert (lo3, hi3) == pytest.approx((-3, 3), abs=0.15)


def test_hdr_interval_holds_68_percent_of_a_skewed_posterior():
    x = np.random.default_rng(2).lognormal(0, 0.5, 100_000)
    best, lo, hi = hdr_interval(x, 1)
    assert np.mean((x >= lo) & (x <= hi)) == pytest.approx(ONE_SIGMA,
                                                           abs=0.002)
    # the shortest such interval: narrower than the equal-tailed one, and
    # shifted towards the peak, which lies inside it
    p16, p84 = np.percentile(x, [15.87, 84.13])
    assert hi - lo < p84 - p16
    assert lo < best < hi
    assert best == pytest.approx(np.exp(-0.25), rel=0.05)   # lognormal mode


def test_kde_grid_hdr_takes_its_mass_from_the_same_grid():
    x = np.random.default_rng(3).normal(0, 1, 50_000)
    xx, pdf = estimate_pdf(x)
    _, lo, hi = credibility_interval_hdr(xx, pdf, sigma=1)
    assert (lo, hi) == pytest.approx((-1, 1), abs=0.04)


def test_table_row_has_peak_errors_and_3_sigma_interval():
    x = np.random.default_rng(4).normal(10, 2, 100_000)
    out = {'best_fit_samples': {}, 'uncertainties_samples': {},
           'confidence_interval_samples': {}}
    row = out_filler(x, '', 'p', 'p', out, method='samples')
    best, up, low, lo3, hi3 = map(float, row.split('\t')[1:])
    # the peak of a near-Gaussian posterior jitters by ~0.1 sigma, which
    # moves the errors around it; their sum (the interval) is precise
    assert best == pytest.approx(10, abs=0.25)
    assert (up, low) == pytest.approx((2, 2), abs=0.25)
    assert up + low == pytest.approx(4, abs=0.05)
    assert (lo3, hi3) == pytest.approx((4, 16), abs=0.3)
    assert out['confidence_interval_samples']['p'] == pytest.approx(
        (lo3, hi3), abs=1e-3)


def _grid_out(path, name, lnz, teff, rng):
    teff = rng.normal(teff, 100, 5000)
    ps = {'teff': teff, 'rad': teff / 1000, 'z': 0.0,
          'loglike': rng.normal(size=teff.size)}
    with open(path / f'{name}_out.pkl', 'wb') as fh:
        pickle.dump({'global_lnZ': lnz, 'posterior_samples': ps,
                     'model_grid': name}, fh)
    return str(path / f'{name}_out.pkl')


def test_bma_is_a_weighted_mixture_of_whole_samples(tmp_path):
    rng = np.random.default_rng(5)
    outs = [_grid_out(tmp_path, 'cool', 0.0, 5000, rng),
            _grid_out(tmp_path, 'hot', np.log(3), 6000, rng)]
    avg = Fitter.bayesian_model_average(outs, ['cool', 'hot'], False,
                                        40_000)
    assert avg['weights'] == pytest.approx({'cool': 0.25, 'hot': 0.75})
    ws = avg['weighted_samples']
    assert set(ws) == {'teff', 'rad'}          # fixed z and loglike left out
    # each draw is one of the grids' samples, whole: rad = teff / 1000 holds
    np.testing.assert_allclose(ws['rad'], ws['teff'] / 1000)
    pool = np.concatenate([pickle.load(open(o, 'rb'))['posterior_samples']
                           ['teff'] for o in outs])
    assert np.isin(ws['teff'], pool).all()
    # the hot grid supplies 3/4 of the draws; the mixture keeps both modes
    assert np.mean(ws['teff'] > 5500) == pytest.approx(0.75, abs=0.01)
    assert np.std(ws['teff']) == pytest.approx(
        np.sqrt(100 ** 2 + 0.25 * 0.75 * 1000 ** 2), rel=0.02)
    np.testing.assert_array_equal(avg['weighted_average']['teff'],
                                  ws['teff'])


def test_bma_max_samples_draws_as_many_as_the_grids_have(tmp_path):
    rng = np.random.default_rng(6)
    outs = [_grid_out(tmp_path, 'a', 0.0, 5000, rng),
            _grid_out(tmp_path, 'b', 0.0, 5100, rng)]
    for n in ('max', None):
        avg = Fitter.bayesian_model_average(outs, ['a', 'b'], False, n)
        assert avg['weighted_samples']['teff'].size == 10_000


def test_estimate_logg_gets_the_log_luminosity_error(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(star_mod, 'estimate',
                        lambda bands, params, **k: seen.update(params)
                        or (4.0, 0.1))
    s = Star('lumtest', 100., -20., offline=True, plx=2.1, plx_e=0.03,
             temp=11500., temp_e=300., lum=77., lum_e=13., verbose=False,
             mag_dict={'GaiaDR2v2_G': (8.9, 0.003), '2MASS_J': (8.8, 0.02)})
    s.estimate_logg(out=str(tmp_path))
    assert seen['LogL'] == pytest.approx((np.log10(77.),
                                          13. / (77. * np.log(10))))


def test_age_fit_gets_the_log_luminosity_error(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(fitter_mod, 'estimate',
                        lambda bands, params, **k: seen.update(params)
                        or (np.ones(3), np.ones(3), np.ones(3)))
    monkeypatch.setattr(fitter_mod, 'order', np.array(
        ['teff', 'logg', 'z', 'dist', 'rad', 'Av']), raising=False)
    star = SimpleNamespace(dist=468., dist_e=5., lum=77., lum_e=13.,
                           mags=np.zeros(len(fitter_mod.iso_mask)),
                           mag_errs=np.zeros(len(fitter_mod.iso_mask)),
                           filter_names=np.array(
                               ['b'] * len(fitter_mod.iso_mask)))
    fake = SimpleNamespace(coordinator=np.zeros(6), star=star, _binary=False,
                           out_folder=str(tmp_path), _threads=1,
                           isochrone_dlogz=0.1)
    bf = {'teff': 11450., 'z': 0., 'dist': 468., 'rad': 2.29, 'Av': 0.38,
          'grav_mass': 1.1, 'lum': 77.}
    unc = {k: (0.05 * v + 0.01, 0.05 * v + 0.01) for k, v in bf.items()}
    unc['lum'] = (11., 13.)
    Fitter._run_estimate_age(fake, bf, unc)
    assert seen['logL'] == pytest.approx((np.log10(77.),
                                          13. / (77. * np.log(10))))
