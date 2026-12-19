import json,urllib.request
for q in ("What is 17*23? Reply with only the number.","Name the capital of Australia. One word."):
    b={"model":__import__("os").environ.get("MODEL","muse-glimmer-1.5-30b-nvfp4"),"messages":[{"role":"user","content":q}],"max_tokens":800,"temperature":0}
    print("   sanity:",json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=100))["choices"][0]["message"]["content"])
