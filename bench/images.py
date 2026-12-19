import base64,io,json,sys,time,urllib.request,urllib.error
from PIL import Image,ImageDraw,ImageFont
n,w,h=map(int,sys.argv[1:4]); f=ImageFont.load_default(size=h//3)
c=[]
for i in range(n):
    im=Image.effect_noise((w,h),40).convert("RGB"); d=ImageDraw.Draw(im); d.rectangle((w//4,h//4,3*w//4,3*h//4),fill="white"); d.text((w//3,h//3),str(101+i*7),fill="black",font=f)
    b=io.BytesIO(); im.save(b,"JPEG"); c.append({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(b.getvalue()).decode()}})
c.append({"type":"text","text":"Each image shows one number. List the numbers in order, comma separated, nothing else."})
t=time.time()
try:
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",json.dumps({"model":__import__("os").environ.get("MODEL","muse-glimmer-1.5-30b-nvfp4"),"messages":[{"role":"user","content":c}],"max_tokens":3000,"temperature":0}).encode(),{"Content-Type":"application/json"}),timeout=300))
    a=r["choices"][0]["message"]["content"]; want=[str(101+i*7) for i in range(n)]
    print(n,f"{w}x{h}",r["usage"]["prompt_tokens"],"prompt tok %.1fs"%(time.time()-t),"CORRECT" if [x.strip() for x in (a or "").split(",")]==want else "MISMATCH",a)
except urllib.error.HTTPError as e: print(n,"HTTP",e.code,e.read()[:200])
