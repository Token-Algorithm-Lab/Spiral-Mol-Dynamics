"""Map the frozen FcRn cavity and audit raw force states without new dynamics."""
import argparse
import json
from pathlib import Path

from extract_fcrn_residue_sets import parse_mmcif, entity_descriptions
from validate_fcrn_esp_force_gate import atoms_from_topology, groups_for, compare, old_vector, sha, dump, SCAN
from scan_fcrn_esp_accuracy import forces, electrostatic


def canonical_name(name):
    return {'HIE': 'HIS', 'HID': 'HIS', 'HIP': 'HIS', 'CYX': 'CYS'}.get(name, name)


def cavity_mapping(atoms, cif, selection):
    tables = parse_mmcif(cif)
    descriptions = entity_descriptions(tables)
    scheme = tables['_pdbx_poly_seq_scheme']
    mapping, keys = {}, {}
    for chain in ('A', 'B'):
        molecule = 'Protein_chain_' + chain
        residues = {}
        for atom in atoms:
            if atom['molecule_type'] == molecule:
                residues[atom['residue_number']] = atom['residue_name']
        rows = [row for row in scheme if row['_pdbx_poly_seq_scheme.asym_id'] == chain]
        if len(rows) != len(residues):
            raise ValueError('Full chain length differs; do not infer residue numbering')
        for (number, name), row in zip(sorted(residues.items()), rows):
            prefix = '_pdbx_poly_seq_scheme.'
            if canonical_name(name) != row[prefix + 'mon_id']:
                raise ValueError(f'Full-chain residue mismatch at {molecule}/{number}')
            author = row[prefix + 'auth_seq_num']
            pdb = row[prefix + 'pdb_seq_num']
            if author not in ('.', '?') and author != pdb:
                raise ValueError('Author/PDB numbering differs; explicit alignment required')
            desc = descriptions[row[prefix + 'entity_id']]
            keys[molecule, number] = (desc, pdb, canonical_name(name))
            mapping[f'{molecule}/{number}'] = {'entity_description': desc, 'pdb_residue_number': pdb,
                                              'residue_name': canonical_name(name),
                                              'author_number_observed': author not in ('.', '?')}
    wanted = {(r['entity_description'], r['auth_seq_id'], r['comp_id'])
              for r in json.loads(selection.read_text())['canonical_residues']}
    present = set(keys.values())
    if wanted - present:
        raise ValueError(f'Unmapped cavity residues: {wanted - present}')
    indices = [i for i, atom in enumerate(atoms)
               if keys.get((atom['molecule_type'], atom['residue_number'])) in wanted]
    return indices, {key: value for key, value in mapping.items()
                     if (value['entity_description'], value['pdb_residue_number'], value['residue_name']) in wanted}


def main(args):
    gate, out = args.gate.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    atoms = atoms_from_topology(SCAN / 'pme-expanded.top')
    groups = groups_for(atoms)
    indices, mapping = cavity_mapping(atoms, args.cif, args.selection)
    groups['ucb_cavity'] = indices
    groups['ucb_cavity_heavy'] = [i for i in indices if not atoms[i]['atom_name'].lstrip('0123456789').startswith('H')]
    report = {'scope': 'post-analysis of completed force gate; no new mdrun',
              'input_sha256': {str(p): sha(p) for p in (args.cif, args.selection, gate / 'report.json', SCAN / 'pme-expanded.top')},
              'script_sha256': sha(Path(__file__)), 'cavity_mapping': mapping,
              'group_counts': {name: len(v) for name, v in groups.items()}, 'comparisons': {}}
    for frame in ('em', 'nvt_5k', 'nvt_50k'):
        refdir = gate / ('dp_p8_560' if frame == 'em' else 'dp_p8_280') / frame
        refstates = {state: forces(refdir / (state + '-forces.xvg')) for state in ('charged', 'neutral')}
        reference = electrostatic(refstates['charged'], refstates['neutral'])
        for case in ('stock_p6_96', 'esp_p6_h012', 'esp_p6_h015', 'esp_p6_h018'):
            folder = gate / case / frame
            states = {state: forces(folder / (state + '-forces.xvg')) for state in ('charged', 'neutral')}
            entry = {'electrostatic': compare(electrostatic(states['charged'], states['neutral']), reference, atoms, groups)}
            for state in ('charged', 'neutral'):
                entry['raw_' + state] = compare(states[state], refstates[state], atoms, groups)
            report['comparisons'][case + '/' + frame] = entry
            print(json.dumps({'case': case, 'frame': frame,
                              'cavity': entry['electrostatic']['groups']['ucb_cavity']['relative_l2'],
                              'raw_charged_protein': entry['raw_charged']['groups']['protein']['relative_l2'],
                              'raw_neutral_max': entry['raw_neutral']['groups']['all']['max_atom_norm_kj_mol_nm']}), flush=True)
    report['limitations'] = ['cavity is the preexisting 5 Angstrom geometric selection, not a biological efficacy gate',
                             'full-chain sequence and residue-name mapping checked against frozen 6C97 scheme',
                             'raw charged/neutral comparisons are diagnostic and may include cross-version bonded differences',
                             'all metrics describe three stored coordinate snapshots, not sampling or energy/virial validation']
    dump(out / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gate', type=Path, required=True)
    parser.add_argument('--cif', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
