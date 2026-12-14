"""Sequential source training -> target smoke -> fixed target pilot, with receipts."""
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_comparison_questions_pipeline')
    out.mkdir()
    metadata={'status':'running','stages':[],'command':sys.argv}
    def save():(out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    save();print(out,flush=True)
    def stage(name,timeout,script,args):
        command=['timeout','--signal=TERM',str(timeout),sys.executable,str(ROOT/'scripts'/script),*args]
        logfile=out/(name+'.log')
        with logfile.open('w') as f:process=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        paths=[Path(line.strip()) for line in logfile.read_text().splitlines() if line.startswith(str(ROOT/'experiments/runs')+'/')]
        if len(paths)!=1:raise RuntimeError(name+' did not report a unique run path; inspect '+str(logfile))
        run=paths[0];receipt=json.loads((run/'metadata.json').read_text())
        metadata['stages'].append({'stage':name,'command':command,'returncode':process.returncode,'run':str(run),
                                   'status':receipt['status'],'failures':receipt['failures']})
        save()
        if process.returncode or receipt['status']!='completed':raise RuntimeError(name+' failed; inspect '+str(logfile))
        print(name+' completed',flush=True)
        return run
    try:
        source=stage('source',2700,'train_comparison_questions.py',['--steps','600','--budget-seconds','2700'])
        checkpoint=source/'head_final.pt'
        stage('target_smoke',600,'diagnose_comparison_questions.py',['--checkpoint',str(checkpoint),'--real-smoke','--steps','2','--episodes','1','--datasets','CropDiseases','ISIC'])
        stage('target',1800,'diagnose_comparison_questions.py',['--checkpoint',str(checkpoint),'--steps','100','--episodes','2'])
        metadata['status']='completed';save();print('completed',flush=True)
    except BaseException as exc:
        metadata['status']='failed';metadata['failure']={'type':type(exc).__name__,'message':str(exc)};save();raise


if __name__=='__main__':main()
