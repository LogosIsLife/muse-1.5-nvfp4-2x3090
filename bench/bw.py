import pynvml as n,time,threading,subprocess,sys,json,statistics as st
n.nvmlInit(); H=[n.nvmlDeviceGetHandleByIndex(i) for i in (0,1)]
T=getattr(n,'NVML_FI_DEV_PCIE_COUNT_TX_BYTES',197); R=getattr(n,'NVML_FI_DEV_PCIE_COUNT_RX_BYTES',198)
def cnt(h):
    o=[]
    for v in n.nvmlDeviceGetFieldValues(h,[T,R]): o.append((v.nvmlReturn,v.valueType,v.value.ullVal))
    return o
def rec(cmd,skip):
    p=subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True); time.sleep(skip)
    t0=time.time(); a=[cnt(h) for h in H]; s=[[],[]]; end=t0
    b=a
    while p.poll() is None:
        for i,h in enumerate(H): s[i].append((n.nvmlDeviceGetPcieThroughput(h,1),n.nvmlDeviceGetPcieThroughput(h,0)))
        if time.time()-end>0.5: end=time.time(); b=[cnt(h) for h in H]
    print(p.stdout.read().strip())
    for i in (0,1):
        dt=end-t0; c=['%.2f'%((b[i][k][2]-a[i][k][2])/dt/1e9) if a[i][k][0]==0 else 'n/a(%d)'%a[i][k][0] for k in (0,1)]
        q=s[i][:-3] or s[i]
        print(' GPU%d link gen%d x%d | counters tx %s rx %s GB/s | sampled mean rx %.2f tx %.2f, max rx %.2f tx %.2f GB/s (n=%d)'%(i,n.nvmlDeviceGetCurrPcieLinkGeneration(H[i]),n.nvmlDeviceGetCurrPcieLinkWidth(H[i]),c[0],c[1],st.mean(x[0] for x in q)/1e6,st.mean(x[1] for x in q)/1e6,max(x[0] for x in q)/1e6,max(x[1] for x in q)/1e6,len(q)))
S=sys.argv[1]
print('IDLE'); rec(['sleep','4'],1)
print('PROSE'); rec(['python3','-I',S+'/gen1.py','prose','3000'],1.5)
print('CODE'); rec(['python3','-I',S+'/gen1.py','code','4000'],1.5)
print('PREFILL'); rec(['python3','-I',S+'/prefill.py','40000'],2)
