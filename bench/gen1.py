import json,sys,time,urllib.request
p={"prose":"Write a detailed 3000-word essay on the history of the steam engine.","code":"Write a complete Python implementation of a B-tree with insert, delete, search, and thorough unit tests. Code only."}[sys.argv[1]]
body={"model":__import__("os").environ.get("MODEL","muse-glimmer-1.5-30b-nvfp4"),"messages":[{"role":"user","content":p}],"max_tokens":int(sys.argv[2]),"temperature":0}
t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=600)); d=time.time()-t
print(sys.argv[1],"%d tok in %.1fs = %.1f tok/s"%(r["usage"]["completion_tokens"],d,r["usage"]["completion_tokens"]/d))
