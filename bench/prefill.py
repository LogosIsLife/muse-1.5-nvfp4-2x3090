import json,sys,time,random,urllib.request
words=open('/usr/share/dict/words').read().split() if __import__('os').path.exists('/usr/share/dict/words') else [f"w{i}" for i in range(50000)]
def run(n_words,seed):
    rnd=random.Random(seed)
    text=f"Run {seed}-{time.time()}. Summarize the following word list in one sentence:\n"+" ".join(rnd.choice(words) for _ in range(n_words))
    body={"model":__import__("os").environ.get("MODEL","muse-glimmer-1.5-30b-nvfp4"),"messages":[{"role":"user","content":text}],"max_tokens":1,"temperature":0,"stream":True,"stream_options":{"include_usage":True}}
    req=urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    t0=time.time(); tf=None; usage=None
    try:
        with urllib.request.urlopen(req,timeout=1800) as r:
            for line in r:
                line=line.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"): continue
                d=json.loads(line[5:])
                if d.get("usage"): usage=d["usage"]
                if tf is None and d.get("choices"): tf=time.time()
    except urllib.error.HTTPError as e:
        print("   HTTP",e.code,e.read()[:200]); return
    t1=time.time(); n=usage["prompt_tokens"]; cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    print("   prompt %7d tok in %6.1fs -> %6.0f tok/s  (cached %s)"%(n,t1-t0,n/(t1-t0),cached),flush=True)
for i,nw in enumerate([int(x) for x in sys.argv[1:]]): run(nw,i+1)
