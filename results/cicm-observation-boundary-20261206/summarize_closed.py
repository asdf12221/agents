from pathlib import Path
import json
import sys

file=Path(sys.argv[1])
if not file.exists():
    sys.exit(0)
rows=[json.loads(line) for line in file.read_text().splitlines()]
if rows:
    print('matched new cases',len(rows),'two-write worlds',len(rows)*4)
    for method in rows[0]['pred']:
        ok_a=ok_b=both=all_ok=cross_flips=cross_follow=correct_beta=0
        for r in rows:
            p=r['pred'][method]
            y=r['ideal']
            ok_a+=sum(a[0]==b[0] for a,b in zip(p,y))
            ok_b+=sum(a[1]==b[1] for a,b in zip(p,y))
            both+=sum(a==b for a,b in zip(p,y))
            all_ok+=p==y
            cross_flips+=sum(p[i][1]!=p[i+2][1] for i in (0,1))
            correct_beta+=sum(p[i][1]==y[i][1] and p[i+1][1]==y[i+1][1] for i in (0,2))
            cross_follow+=sum(p[i][1]==p[i][0] and p[i][0]!=y[i][1] for i in range(4))
        print(method,dict(alpha=ok_a,beta=ok_b,both_writes=both,all_worlds=all_ok,
                         beta_true_switch=correct_beta,beta_alpha_flip=cross_flips,beta_wrongly_copies_alpha=cross_follow))
