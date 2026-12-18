"""Two CPU reruns: native double PME reads the exact ESP TPR pair."""
import argparse
from pathlib import Path

from validate_fcrn_esp_force_gate import (
    HOME, SOURCE, SCAN, atoms_from_topology, groups_for, engine, rerun,
    tpr_pair, old_vector, compare, dump, sha,
)
from analyze_fcrn_force_gate import cavity_mapping


def main(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    atoms = atoms_from_topology(SCAN / 'pme-expanded.top')
    groups = groups_for(atoms)
    indices, mapping = cavity_mapping(atoms, HOME / '6C97.cif', HOME / 'ucb_cavity_residues.json')
    groups['ucb_cavity'] = indices
    build = HOME / 'build/gromacs-2026.3-double-reference'
    runtime = engine('double', build / 'bin/gmx_d', build / 'lib', out)
    bridge, receipt = rerun('native_reads_esp_tpr', 'nvt_50k', tpr_pair(SCAN / 'esp_p6_h012'),
                            SOURCE / 'nvt_50k.gro', runtime, out)
    gate = args.gate.resolve()
    reference = old_vector(gate / 'dp_p8_280/nvt_50k')
    esp = old_vector(gate / 'esp_p6_h012/nvt_50k')
    report = {'scope': 'same ESP TPR and 100 ps coordinates; Gaussian PME vs ESP numerical paths',
              'script_sha256': sha(Path(__file__)), 'engine': runtime[2], 'receipt': receipt,
              'native_esp_tpr_vs_dense_reference': compare(bridge, reference, atoms, groups),
              'esp_vs_native_same_tpr': compare(esp, bridge, atoms, groups), 'cavity_mapping': mapping,
              'limitations': ['native reference uses the Gaussian split, ESP uses the prolate split',
                              'ordinary p6/96/rtol1e-5 bridge is not an exact reference',
                              'this isolates input lineage but does not identify a faulty ESP subcomponent']}
    dump(out / 'report.json', report)
    for key in ('native_esp_tpr_vs_dense_reference', 'esp_vs_native_same_tpr'):
        print(key, report[key]['groups'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
