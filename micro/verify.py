import subprocess, torch, json
from model import Atlas
m=Atlas(); m.load_state_dict(torch.load('out/checkpoint.pt',weights_only=True)); m.eval()
report=[]
for ids in [[2],[2,3,4],[12,55,99,123]]:
    with torch.no_grad(): expected=m(torch.tensor([ids]))[0,-1]
    actual=torch.tensor([float(x) for x in subprocess.check_output(['./infer','out/weights.bin',*map(str,ids)],text=True).split()])
    error=float((actual-expected).abs().max()); report.append({'ids':ids,'max_error':error}); assert error<0.002,error
open('out/native-parity.json','w').write(json.dumps(report,indent=2))
