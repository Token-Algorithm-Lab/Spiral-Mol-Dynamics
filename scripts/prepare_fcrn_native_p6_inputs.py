"""Package hash-checked frozen inputs and independent references for GPU validation."""
import argparse
import json
from pathlib import Path
import tarfile

from validate_fcrn_esp_force_gate import HOME, SCAN, sha


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    gate=HOME/'fcrn-esp-force-gate-20260925'
    prior=json.loads((gate/'report.json').read_text())
    controls=json.loads((gate/'charge-only-controls-v2/report.json').read_text())
    energy_path=HOME/'fcrn-esp-energy-gate-20260925/report.json'
    virial_path=HOME/'fcrn-esp-virial-gate-20260925/dp_p8_280/report.json'
    energy=json.loads(energy_path.read_text())
    virial=json.loads(virial_path.read_text())
    files={}
    for state in ('charged','neutral'):
        receipt=prior['cases']['esp_p6_h015']['em']['states'][state]
        path=Path(receipt['tpr'])
        if sha(path)!=receipt['tpr_sha256']:raise ValueError('TPR changed')
        files[state+'.tpr']=path
    references={}
    for frame,info in prior['frames'].items():
        path=Path(info['path'])
        if sha(path)!=prior['cases']['esp_p6_h015'][frame]['gro_sha256']:raise ValueError('GRO changed')
        files['frames/'+frame+'.gro']=path
        case='dp_p8_560' if frame=='em' else 'dp_p8_280'
        for state in ('charged','neutral'):
            root=gate if state=='charged' else gate/'charge-only-controls-v2'
            path=root/case/frame/(state+'-forces.xvg')
            expected=(prior['cases'][case][frame]['states'][state]['force_sha256'] if state=='charged'
                      else controls['controls'][case]['frames'][frame]['neutral_force_sha256'])
            if sha(path)!=expected:raise ValueError('Reference force changed')
            files['reference/'+frame+'/'+state+'-forces.xvg']=path
        references[frame]={'force_reference':case,
            'electrostatic_energy_kj_mol':energy['cases'][case][frame]['electrostatic_kj_mol'],
            'electrostatic_virial_kj_mol':virial['frames'][frame]['electrostatic_virial_kj_mol']}
    files.update({'pme-expanded.top':SCAN/'pme-expanded.top','6C97.cif':HOME/'6C97.cif',
                  'ucb_cavity_residues.json':HOME/'ucb_cavity_residues.json'})
    manifest={'files':{name:{'path':str(path),'sha256':sha(path)} for name,path in files.items()},
        'references':references,'force_authority_sha256':sha(gate/'charge-only-controls-v2/report.json'),
        'energy_authority_sha256':sha(energy_path),'virial_authority_sha256':sha(virial_path),
        'scope':'Unchanged p6/72 TPR pair and three frozen GROs; CPU double force/energy/virial references'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with tarfile.open(out/'inputs.tar.gz','x:gz') as tar:
        tar.add(out/'manifest.json',arcname='manifest.json')
        for name,path in files.items():tar.add(path,arcname=name)
    print(json.dumps({'archive_sha256':sha(out/'inputs.tar.gz'),'bytes':(out/'inputs.tar.gz').stat().st_size}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output.resolve())
