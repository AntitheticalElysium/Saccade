"""CPU analytic controls for Stage B's interpretation; no model or GPU imports."""
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit, ndtr


def main():
    z, w = hermgauss(160)
    z, w = z*np.sqrt(2), w/np.sqrt(np.pi)
    cases = []
    for p, ratio in ((.15, 1), (.8, 2), (.8, 3), (.5, 4)):
        # Y in {0,delta}, N(0,sigma^2) noise; work in sigma=1 units.
        # f(D)=P(Y=delta | X), the exact conditional-mean denoiser.
        post = lambda x: expit(np.log(p/(1-p)) + ratio*x - ratio**2/2)
        true_mean = (1-p)*np.dot(w, post(z)) + p*np.dot(w, post(z+ratio))
        pure_mean = np.dot(w, post(z))
        cases.append(dict(probability=p, separation_over_sigma=ratio,
            exact_field_mean_on_real_plus_noise=float(true_mean),
            exact_field_mean_on_pure_noise=float(pure_mean),
            rho=float(pure_mean/true_mean),
            apparent_leak=float(true_mean-pure_mean),
            would_trigger_R2_lacks_and_R3_leak=bool(pure_mean/true_mean <= .5 and true_mean-pure_mean > .2)))
        assert abs(true_mean-p) < 1e-6
    # Exact dimensions of IPB.FRAME from the executable feature constructors.
    dims = dict(periphery=81*16, glimpse=9*64, fixation=49, lighting=8,
                reward=1, termination=1, previous_action=17, predicted_belief=256, validity=1)
    d = sum(dims.values())
    row = np.arange(8*d+256+17+49)
    n_last = len(row)-(256+17+49)
    last = row[7*d:8*d]
    bp_offset = sum(v for k,v in dims.items() if k not in ('predicted_belief','validity'))
    leaked = last[bp_offset:bp_offset+256]
    assert len(leaked)==256 and leaked[0]==7*d+bp_offset
    result = dict(
        scope='Analytic instrument controls, not results on F2 or F2.1',
        perfect_Bayes_denoiser=cases,
        last_frame_feature_layout=dict(width=d, widths=dims, last_frame_control_contains_prior_belief_columns=len(leaked)),
        binary_accuracy_at_sigma_star=float(ndtr(1)),
        shortcut_grid_pure_noise_probability_if_step_size_uniform_over_1_2_4_8=float(np.mean([1, .5, .25, .125])))
    out = Path(__file__).resolve().parent/'INTERPRETATION_CHECKS.json'
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
