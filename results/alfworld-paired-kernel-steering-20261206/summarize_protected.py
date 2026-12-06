import json
import sys
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1])
rows = [json.loads(line) for line in path.read_text().splitlines()]
if not rows:
    sys.exit('No completed decisions')
print('decisions',len(rows),'games',len({row['game'] for row in rows}))
for method in rows[0]['results']:
    result = Counter()
    for row in rows:
        gold = row['gold']
        original = row['results']['base']
        chosen = row['results'][method]
        result['correct'] += chosen == gold
        result['changed'] += chosen != original
        result['repair'] += original != gold and chosen == gold
        result['harm'] += original == gold and chosen != gold
    print(method, dict(result))
