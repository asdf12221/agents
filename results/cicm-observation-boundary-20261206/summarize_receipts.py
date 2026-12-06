import json
import sys
from collections import Counter

rows=[json.loads(line) for line in open(sys.argv[1])]
print("cases",len(rows))
modes=('hidden','correct','changed','prompt')
for m in modes:
    print(m,"correct",sum(r['prediction'][m]==r['gold'] for r in rows))
print("any flip after revealing receipt",sum(r['prediction']['hidden']!=r['prediction']['correct'] for r in rows))
print("any flip only swapping receipt",sum(r['prediction']['changed']!=r['prediction']['correct'] for r in rows))
print("true target in both receipt conditions",sum(r['prediction']['correct']==r['prediction']['changed']==r['gold'] for r in rows))
for mode,value in [('correct','receipt'),('changed','alternative')]:
    print(mode,"copies receipt",sum(r['prediction'][mode]==r[value] for r in rows))
print("flips from same-slot receipt revealed",dict(Counter(
    (r['prediction']['hidden']==r['gold'],r['prediction']['correct']==r['gold']) for r in rows
)))
