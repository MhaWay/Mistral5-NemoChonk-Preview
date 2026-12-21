"""Payload ceilings. Optional argument is a vLLM log captured from startup."""
import re, sys
from pathlib import Path
row = 256 + 32
index = 128 + 4
for gib in (10,11):
    for name,size in [('FP8',528),('hybrid',row)]:
        print(gib,name,'payload ceiling',gib*2**30//(9*(size+index)))
if len(sys.argv)>1:
    log=Path(sys.argv[1]).read_text(errors='replace')
    caps=re.findall(r'GPU KV cache size:\s*([\d,]+) tokens',log)
    if not caps or 'NANO_HYBRID_KV=1 K/V=E2M1' not in log:
        sys.exit('Incomplete evidence. Use the log of a single fresh hybrid launch.')
    n=int(caps[-1].replace(',',''))
    print('Reported pool',n,'margin vs 3M',n-3000000,'margin vs 3 x 1Mi',n-3145728)
    if n<3000000:
        sys.exit('Below target')
