import os
import pandas as pd

dirpath = os.path.dirname(__file__)
demog_path = os.path.join(dirpath, 'demographics.txt')
output_path = os.path.join(dirpath, 'labels.csv')

# Read demographics; handle tab-separated with possible multiple spaces
try:
    dem = pd.read_csv(demog_path, sep='\t', engine='python', dtype=str)
except Exception as e:
    # try whitespace
    dem = pd.read_csv(demog_path, sep='\s+', engine='python', dtype=str)

# Normalize ID column
if 'ID' not in dem.columns:
    # try first column name
    dem.columns = [c.strip() for c in dem.columns]

if 'ID' not in dem.columns:
    raise RuntimeError('Could not find ID column in demographics.txt')

# Ensure Weight column exists; if not, create NaNs
if 'Weight' not in dem.columns:
    dem['Weight'] = ''

# Build a map from ID -> weight
dem = dem.set_index('ID')
weight_map = dem['Weight'].to_dict()

rows = []
for fname in sorted(os.listdir(dirpath)):
    if not fname.lower().endswith('.txt'):
        continue
    if fname.lower() in ('demographics.txt', 'format.txt'):
        continue
    base = os.path.splitext(fname)[0]
    # subject prefix before last underscore
    if '_' in base:
        prefix = base.rsplit('_', 1)[0]
    else:
        prefix = base
    label = 1 if 'pt' in prefix.lower() else 0
    weight = weight_map.get(prefix, '')
    rows.append({'id': base, 'subject': prefix, 'label': label, 'weight': weight})

out = pd.DataFrame(rows)
out = out[['id','label','weight']]
out.to_csv(output_path, index=False)
print('Wrote', output_path, 'with', len(out), 'rows')

