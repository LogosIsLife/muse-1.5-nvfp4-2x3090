#!/bin/bash
# usage: ab.sh "label:ENV=val ENV=val" ...   starts/stops its own Muse server on :8099 for each config
cd "$(dirname "$0")"; PY=${PY:-${VENV:-$HOME/venvs/vllm-muse}/bin/python}
curl -s -m 2 localhost:8099/health >/dev/null && { echo "port 8099 busy"; exit 1; }
for c in "$@"; do
  label=${c%%:*}; envs=${c#*:}
  echo "######## $label ($envs) $(date +%T)"; L=$PWD/server-$label.log
  env $envs setsid ../run-muse-nvfp4-dflash2-tp2.sh >$L 2>&1 & S=$!
  ok=0; for i in $(seq 300); do sleep 3; curl -sf -m 2 localhost:8099/health >/dev/null && { ok=1; break; }; kill -0 $S 2>/dev/null || break; done
  if [ $ok = 1 ]; then
    echo "ready after $((i*3))s"; grep -hE 'all-reduce backends|GPU KV cache size' $L | sed 's/.*\] //' | cut -c1-150 | sort -u | head -4
    $PY sanity.py; $PY vbench.py 2; $PY gen1.py prose 3000; $PY gen1.py code 4000; $PY conc.py 4; $PY conc.py 8
    echo " prefill"; $PY prefill.py 2000 10000 40000
    grep -h 'Mean acceptance length' $L | sed -E 's/.*(Mean acceptance length: [0-9.]+).*/\1/' | sort | uniq -c | sort -k5 -n | sed -n '1p;$p'
    nvidia-smi --query-gpu=index,temperature.gpu,power.draw,memory.used --format=csv,noheader
  else echo "FAILED"; grep -vE '^\s*$' $L | tail -25 | cut -c1-300; fi
  kill -TERM -- -$S; for i in $(seq 40); do sleep 1; kill -0 -- -$S 2>/dev/null || break; done; kill -KILL -- -$S 2>/dev/null; sleep 5
done; echo ALLDONE
