# usage: ppl.py <model-name> [out.json]   perplexity of fixed texts via prompt_logprobs, plus greedy continuations
import json,sys,math,urllib.request
import os; R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M=sys.argv[1]; U="http://127.0.0.1:8099/v1/completions"
texts={
 "prose":open(R+"/README.md").read()[:6000],
 "code":open(R+"/vllm-stock-backup/muse_glimmer.py").read()[20000:26000],
 "wiki":("The steam engine is a heat engine that performs mechanical work using steam as its working fluid. "
  "The steam engine uses the force produced by steam pressure to push a piston back and forth inside a cylinder. "
  "This pushing force can be transformed, by a connecting rod and crank, into rotational force for work. "
  "The term steam engine is most commonly applied to reciprocating engines as just described, although some authorities "
  "have also referred to the steam turbine and devices such as Hero's aeolipile as steam engines. The essential feature of "
  "steam engines is that they are external combustion engines, where the working fluid is separated from the combustion products. "
  "The ideal thermodynamic cycle used to analyze this process is called the Rankine cycle. In general usage, the term steam engine "
  "can refer to either complete steam plants, including boilers, such as railway steam locomotives and portable engines, or may refer "
  "to the piston or turbine machinery alone, as in the beam engine and stationary steam engine.")}
def post(b): return json.load(urllib.request.urlopen(urllib.request.Request(U,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600))
out={}
for k,t in texts.items():
    r=post({"model":M,"prompt":t,"max_tokens":1,"temperature":0,"prompt_logprobs":1})
    pl=r["choices"][0]["prompt_logprobs"]; ids=[]; lps=[]
    for d in pl[1:]:
        # the actual token is the first entry (rank may be >1)
        tid,info=next(iter(d.items())); lps.append(info["logprob"]); ids.append(int(tid))
    top1=sum(1 for d in pl[1:] if next(iter(d.values())).get("rank")==1)/len(lps)
    out[k]={"n":len(lps),"nll":-sum(lps)/len(lps),"ppl":math.exp(-sum(lps)/len(lps)),"top1":top1,"lps":lps}
    print(f"   {k:6s} {len(lps):5d} tok  nll {out[k]['nll']:.4f}  ppl {out[k]['ppl']:.3f}  top-1 {top1*100:.1f}%")
g=post({"model":M,"prompt":"def quicksort(arr):\n    \"\"\"Sort a list with quicksort.\"\"\"\n","max_tokens":120,"temperature":0})
out["greedy"]=g["choices"][0]["text"]; print("   greedy:",repr(out["greedy"][:160]))
if len(sys.argv)>2: json.dump(out,open(sys.argv[2],"w"))
