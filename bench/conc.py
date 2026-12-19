import json,time,urllib.request,concurrent.futures as cf,sys
T=["a B-tree","a red-black tree","an LRU cache with TTL","a JSON parser","a regex engine","an A* pathfinder","a thread pool","a trie with fuzzy search"]
def one(t):
    b={"model":__import__("os").environ.get("MODEL","muse-glimmer-1.5-30b-nvfp4"),"messages":[{"role":"user","content":f"Write a complete Python implementation of {t} with unit tests. Code only."}],"max_tokens":1500,"temperature":0}
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600))["usage"]["completion_tokens"]
n=int(sys.argv[1]); t=time.time()
with cf.ThreadPoolExecutor(n) as e: k=sum(e.map(one,T[:n]))
print("   x%d concurrent: %d tok = %.1f tok/s aggregate"%(n,k,k/(time.time()-t)),flush=True)
