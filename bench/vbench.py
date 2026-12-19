import json,sys,time,urllib.request
def run(prompt,max_tokens=1500):
    body={"model":__import__("os").environ.get("MODEL","muse-glimmer-1.5-30b-nvfp4"),"messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"temperature":0,"stream":True,"stream_options":{"include_usage":True}}
    req=urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t0=time.time(); tf=None; usage=None; chunks=0
    with urllib.request.urlopen(req,timeout=600) as r:
        for line in r:
            line=line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            d=json.loads(line[5:])
            if d.get("usage"): usage=d["usage"]
            if d.get("choices"):
                delta=d["choices"][0].get("delta",{})
                if tf is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")): tf=time.time()
                chunks+=1
    t1=time.time(); n=usage["completion_tokens"]
    print("   gen %d tok @ %.1f tok/s  (ttft %.2fs, prompt %d tok, total %.1fs)"%(n,(n-1)/(t1-tf),tf-t0,usage["prompt_tokens"],t1-t0),flush=True)
run("Say hi.",30)
for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 1):
    print(" prose"); run("Write a detailed 1500-word essay on the history of the steam engine.")
    print(" code"); run("Write a Python implementation of an LRU cache class with get and put, plus unit tests. Code only.")
