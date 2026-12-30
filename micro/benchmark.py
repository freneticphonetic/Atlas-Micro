"""Isolated CPU benchmark; never writes production weights."""
import ast, json, os, platform, random, resource, statistics, subprocess, sys, tempfile, time
from pathlib import Path
import torch
from model import Atlas,V
def worker(threads,length):
    torch.set_num_threads(threads)
    torch.manual_seed(42); random.seed(42)
    m=Atlas(); opt=torch.optim.AdamW(m.parameters(),lr=.001)
    x=torch.randint(0,V,(8,length+1))
    def step():
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(m(x[:,:-1]).flatten(0,1),x[:,1:].reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
        assert torch.isfinite(loss)
    for _ in range(2): step()
    times=[]
    for _ in range(5):
        t=time.perf_counter(); step(); times.append(time.perf_counter()-t)
    source=Path(__file__).with_name('train.py')
    tree=ast.parse(source.read_text())
    helpers=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('save_resume','restore')],type_ignores=[])
    assert len(helpers.body)==2
    env=dict(torch=torch,random=random,m=m,fingerprint=lambda:{'benchmark':'fixed'})
    exec(compile(helpers,str(source),'exec'),env)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'checkpoint.pt'
        t=time.perf_counter(); env['save_resume'](p,'pretrain',7,opt); save=time.perf_counter()-t
        size=p.stat().st_size
        t=time.perf_counter(); env['restore'](p,opt); restore=time.perf_counter()-t
    return dict(threads=threads,batch=8,sequence=length,parameters=sum(p.numel() for p in m.parameters()),step_seconds=times,median_step_seconds=statistics.median(times),tokens_per_second=8*length*5/sum(times),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,checkpoint_bytes=size,save_seconds=save,restore_seconds=restore)
if __name__=='__main__':
    if len(sys.argv)>1:
        print(json.dumps(worker(int(sys.argv[1]),int(sys.argv[2]))))
    else:
        cores=len(os.sched_getaffinity(0))
        results=[]
        for threads in sorted({1,min(2,cores),min(4,cores)}):
            for length in (64,128,255):
                row=json.loads(subprocess.check_output([sys.executable,__file__,str(threads),str(length)],text=True))
                results.append(row); print(json.dumps(row),flush=True)
        report=dict(platform=platform.platform(),torch=torch.__version__,available_cpus=cores,results=results,scope='Synthetic fixed batches; Linux process peak RSS includes checkpoint restore; local disk I/O only; excludes dataset and network upload')
        Path('benchmark-report.json').write_text(json.dumps(report,indent=2))
