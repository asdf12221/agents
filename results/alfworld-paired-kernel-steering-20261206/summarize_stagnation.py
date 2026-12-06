import json
import sys
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1])
rows = []
for line in path.read_text().splitlines():
    try:
        rows.append(json.loads(line))
    except json.JSONDecodeError:
        continue
if not rows:
    sys.exit('No completed checkpoints')
games = {x['game'] for x in rows}
layouts = {Path(g).parent.parent.name.split('-')[-1] for g in games}
print(f'{len(rows)} checkpoints across {len(games)} games and {len(layouts)} layouts')
for method in rows[0]['results']:
    result = Counter()
    for row in rows:
        base = row['results']['base']
        chosen = row['results'][method]
        result['new1'] += chosen[1]
        result['new2'] += chosen[2]
        result['action_changed'] += chosen[0] != base[0]
        result['repair2'] += chosen[2] and not base[2]
        result['harm2'] += base[2] and not chosen[2]
    print(method, dict(result))
