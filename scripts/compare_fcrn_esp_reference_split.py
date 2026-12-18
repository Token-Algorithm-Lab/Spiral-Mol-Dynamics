"""Compare ESP polynomial and analytic-reference reciprocal split reruns."""
import json
from pathlib import Path
import sys

from analyze_fcrn_reciprocal_components import (
    DATA, EM, ESP, PME, add, load_xvg, metrics, norm, read_gro_keys,
    subtract, traced_reciprocal,
)


ROOT = Path(__file__).resolve().parents[1]
VARIANT = ESP / 'reference-split-v5'
SCALE_H1 = ESP / 'scale-h1'
OUT = DATA / 'reference-split-comparison.json'


def main():
    gro_keys, box, gro_coords = read_gro_keys(EM)
    base_trace = ESP / 'matched-trace/charged'
    ref_trace = VARIANT / 'charged/trace'
    pme_trace = PME / 'charged/trace'
    base_recip = traced_reciprocal(base_trace, gro_keys, box, gro_coords)
    ref_recip = traced_reciprocal(ref_trace, gro_keys, box, gro_coords)
    pme_recip = traced_reciprocal(pme_trace, gro_keys, box, gro_coords)
    h1_recip = traced_reciprocal(SCALE_H1 / 'charged/trace', gro_keys, box, gro_coords)

    def total(folder):
        return subtract(load_xvg(folder / 'charged/total-forces.xvg'),
                        load_xvg(folder / 'neutral/total-forces.xvg'))

    def matched_total():
        return subtract(load_xvg(ESP / 'matched-trace/charged-total-forces.xvg'),
                        load_xvg(ESP / 'matched-trace/neutral-total-forces.xvg'))

    base_total = matched_total()
    ref_total = total(VARIANT)
    h1_total = total(SCALE_H1)
    pme_total = subtract(load_xvg(PME / 'charged/total-forces.xvg'),
                         load_xvg(PME / 'neutral/total-forces.xvg'))
    base_short = subtract(base_total, base_recip)
    ref_short = subtract(ref_total, ref_recip)
    pme_short = subtract(pme_total, pme_recip)
    h1_short = subtract(h1_total, h1_recip)

    def difference_norm(a, b):
        return norm(subtract(a, b))

    base_rec_error = subtract(base_recip, pme_recip)
    ref_rec_error = subtract(ref_recip, pme_recip)
    base_total_error = subtract(base_total, pme_total)
    ref_total_error = subtract(ref_total, pme_total)
    h1_rec_error = subtract(h1_recip, pme_recip)
    h1_total_error = subtract(h1_total, pme_total)
    ref_change = subtract(ref_recip, base_recip)
    report = {
        'scope': 'same frozen FcRn frame; polynomial ESP evaluator vs analytic PSWF Fourier reference evaluator',
        'parameters': {'pme_order': 6, 'grid': [96, 96, 96], 'ewald_rtol': 1e-5},
        'relative_l2_vs_stock_pme': {
            'baseline_polynomial': {
                'reciprocal': metrics(base_recip, pme_recip),
                'nonreciprocal': metrics(base_short, pme_short),
                'total': metrics(base_total, pme_total),
            },
            'analytic_reference': {
                'reciprocal': metrics(ref_recip, pme_recip),
                'nonreciprocal': metrics(ref_short, pme_short),
                'total': metrics(ref_total, pme_total),
            },
        },
        'variant_effect': {
            'reciprocal_change_norm': norm(ref_change),
            'fraction_of_baseline_reciprocal_error_removed':
                1.0 - norm(ref_rec_error) / max(norm(base_rec_error), 1e-300),
            'fraction_of_baseline_total_error_removed':
                1.0 - norm(ref_total_error) / max(norm(base_total_error), 1e-300),
            'baseline_reciprocal_error_norm': norm(base_rec_error),
            'reference_reciprocal_error_norm': norm(ref_rec_error),
            'baseline_total_error_norm': norm(base_total_error),
            'reference_total_error_norm': norm(ref_total_error),
            'reference_nonreciprocal_error_norm': difference_norm(ref_short, pme_short),
        },
        'h1_scale_variant_vs_stock_pme': {
            'reciprocal': metrics(h1_recip, pme_recip),
            'nonreciprocal': metrics(h1_short, pme_short),
            'total': metrics(h1_total, pme_total),
            'reciprocal_error_norm': norm(h1_rec_error),
            'total_error_norm': norm(h1_total_error),
            'reciprocal_force_change_from_baseline_norm': norm(subtract(h1_recip, base_recip)),
            'total_force_change_from_baseline_norm': norm(subtract(h1_total, base_total)),
            'fraction_of_baseline_reciprocal_error_removed':
                1.0 - norm(h1_rec_error) / max(norm(base_rec_error), 1e-300),
            'fraction_of_baseline_total_error_removed':
                1.0 - norm(h1_total_error) / max(norm(base_total_error), 1e-300),
        },
        'interpretation_limitations': [
            'single frame only',
            'ESP 2026.0 and stock PME 2026.3 remain different revisions',
            'scalar reference variant changes SIMD execution in the isolated PME solve object',
            'this isolates polynomial evaluation but not other PSWF influence or real-space terms',
        ],
    }
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr)
        raise
