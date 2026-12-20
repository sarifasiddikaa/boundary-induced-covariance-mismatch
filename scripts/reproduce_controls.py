from pathlib import Path
import sys, zipfile, json, shutil
root=Path(__file__).resolve().parents[1]
source=root/'experiments/distortion_controls'
sys.path.insert(0,str(source))
import extension as E
archive=root/'data/archives/spl_final_experiment_results.zip'
# Original analyze() writes a complete result archive under E.BASE and uses
# paths relative to E.BASE. Stage an isolated copy under the ignored output tree.
work=root/'reproduced/distortion_controls'
work.mkdir(parents=True,exist_ok=True)
for name in ('extension.py','analysis.py','fresh.py','original_functions.py','previous_sensitivity.py','known_exclusions.json','baseline_protocol.json','baseline_checksums.json','README.txt','self_test.py','run_all.sh'):
    shutil.copy2(source/name,work/name)
E.BASE=work
cache=work/'checkpoints';cache.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    (cache/'protocol.json').write_bytes(z.read('checkpoints/protocol.json'))
    for scene in E.IDS:
        for suffix in ('.csv.gz','.json'):
            name=f'scene_{scene}{suffix}'
            (cache/name).write_bytes(z.read('checkpoints/'+name))
E.analyze(root/'data/archives',cache,work/'results')
