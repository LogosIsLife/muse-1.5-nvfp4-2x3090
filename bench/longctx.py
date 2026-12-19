# usage: longctx.py <target_prompt_tokens> [max_tokens]   decode speed for prose and code with a long prompt in context
import glob,json,os,sys,time,urllib.request
M=os.environ.get("MODEL","muse-glimmer-1.5-30b-nvfp4"); B="http://127.0.0.1:8099"
N=int(sys.argv[1]); MAXTOK=int(sys.argv[2]) if len(sys.argv)>2 else 1500
def post(path,b,stream=False):
    r=urllib.request.urlopen(urllib.request.Request(B+path,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=3600)
    return r if stream else json.load(r)
def ntok(t): return post("/tokenize",{"model":M,"prompt":t})["count"]
def corpus(files,n):
    """concatenate files until at least n tokens (sized with the server's tokenizer), then trim to n"""
    out=[]; chars=0; text=""; k=0
    for f in files:
        try: t=open(f,errors="ignore").read()
        except Exception: continue
        if len(t)<2000: continue
        out.append(f"\n\n===== {os.path.basename(f)} =====\n{t}"); chars+=len(out[-1])
        if chars>n*3.0:
            text="".join(out); k=ntok(text)
            if k>=n: break
    else:
        text="".join(out); k=ntok(text)
    while k>n+200:
        text=text[:int(len(text)*n/k)]; k=ntok(text)
    return text
SP=os.environ.get("VENV",os.path.expanduser("~/venvs/vllm-muse"))+"/lib/python3.12/site-packages"
code_files=sorted(glob.glob(SP+"/vllm/v1/**/*.py",recursive=True))
prose_files=sorted(glob.glob("/usr/share/common-licenses/*"))+sorted(glob.glob("/usr/share/doc/**/*.txt",recursive=True))+sorted(glob.glob("/usr/share/doc/**/README*",recursive=True))+sorted(glob.glob(SP+"/**/*.md",recursive=True))+sorted(glob.glob(SP+"/**/*.rst",recursive=True))
cases={"prose":(corpus([f for f in prose_files if not f.endswith(".gz")],N),"Using the documents above as source material, write a detailed 1500-word essay on the main themes they cover. Prose only."),
       "code":(corpus(code_files,N),"Using the code above as reference, write a complete new Python module implementing an LRU request cache for this scheduler, with thorough unit tests. Code only.")}
def run(kind,tag):
    ctx,q=cases[kind]
    body={"model":M,"messages":[{"role":"user","content":f"Run {tag}.\n{ctx}\n\n{q}"}],"max_tokens":MAXTOK,"temperature":0,"stream":True,"stream_options":{"include_usage":True}}
    t0=time.time(); tf=None; usage=None
    for line in post("/v1/chat/completions",body,stream=True):
        line=line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"): continue
        d=json.loads(line[5:])
        if d.get("usage"): usage=d["usage"]
        if d.get("choices"):
            dl=d["choices"][0].get("delta",{})
            if tf is None and (dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")): tf=time.time()
    t1=time.time(); n=usage["completion_tokens"]; p=usage["prompt_tokens"]
    print(f"   {kind:5s} prompt {p:7d} tok: prefill {tf-t0:6.1f}s ({p/(tf-t0):5.0f} tok/s)  decode {n} tok @ {(n-1)/(t1-tf):6.1f} tok/s",flush=True)
for kind in ("prose","code"):
    for rep in (1,2): run(kind,f"{kind}-{rep}-{time.time()}")
