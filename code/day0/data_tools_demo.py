"""CPU Day 0 commands, measurements, and reproducible output capture."""
from pathlib import Path
import os
import sys
import time
import json
import sqlite3
import numpy as np
import pandas as pd
import duckdb
from logs_to_table import logs_to_table
# Reader files go to work/day0/p0i. The author names another folder with DATA_TOOLS_OUT=...
OUT = Path(os.environ.get('DATA_TOOLS_OUT', 'work/day0/p0i'))
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_json('runs/36/seed-0/metrics.jsonl', lines=True)
tidy = logs_to_table('runs/multigpu')
con = duckdb.connect(config={'threads': 4})
con.register('metrics', df)
con.register('tidy', tidy)
commands = [
('Load JSONL', 'print(df.shape)'),
('Inspect rows', "print(df[['step','train_loss']].head(2).to_string(index=False))"),
('Inspect types', "print(df[['step','train_loss']].dtypes.to_string())"),
('Select columns', "print(df[['step','val_loss']].tail(1).to_string(index=False))"),
('Filter rows', "print(df.loc[df.step >= 250, ['step','val_loss']].to_string(index=False))"),
('Group observations', "print(tidy.groupby('metric').value.mean().round(4).to_string())"),
('Sort results', "print(df.sort_values('val_loss')[['step','val_loss']].head(1).to_string(index=False))"),
('Merge safely', "print(df[['step','val_loss']].merge(df[['step','lr']],on='step',validate='one_to_one').tail(1).to_string(index=False))"),
('Pivot to wide', "print(tidy.pivot(index=['source','record','step'], columns='metric', values='value').shape)"),
('Measure memory', "print('bytes=', int(tidy.memory_usage(deep=True).sum())); compact=tidy.copy(); compact['metric']=compact.metric.astype('category'); print('category_bytes=',int(compact.memory_usage(deep=True).sum()))"),
('Count missing values', "print(df[['step','val_loss']].isna().sum().to_string())"),
('Read JSON arrays', "print(logs_to_table('runs/multigpu2').groupby('source').size().to_string())"),
('SQL SELECT', "print(con.sql('SELECT step, train_loss FROM metrics ORDER BY step LIMIT 2').df().to_string(index=False))"),
('SQL WHERE', "print(con.sql('SELECT step, val_loss FROM metrics WHERE step >= 250 ORDER BY step').df().to_string(index=False))"),
('SQL GROUP BY', "print(con.sql('SELECT metric, round(avg(value),4) AS mean FROM tidy GROUP BY metric ORDER BY metric').df().to_string(index=False))"),
('SQL JOIN', "print(con.sql('SELECT a.step,a.val_loss,b.lr FROM metrics a JOIN metrics b ON a.step=b.step ORDER BY a.step DESC LIMIT 1').df().to_string(index=False))"),
('SQL window', "print(con.sql('SELECT step, round(val_loss-lag(val_loss) OVER (ORDER BY step),4) AS change FROM metrics ORDER BY step LIMIT 3').df().to_string(index=False))"),
('Write CSV and Parquet', "tidy.to_csv(OUT/'multi.csv',index=False); tidy.to_parquet(OUT/'multi.parquet',index=False); print('csv_bytes=',(OUT/'multi.csv').stat().st_size,'parquet_bytes=',(OUT/'multi.parquet').stat().st_size)"),
('Query Parquet directly', f"print(con.sql(\"SELECT count(*) AS rows FROM read_parquet('{OUT.as_posix()}/multi.parquet')\").df().to_string(index=False))"),
('Plot from pandas', "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; ax=df.plot(x='step',y=['train_loss','val_loss']); ax.set_ylabel('loss (nats)'); plt.savefig(OUT/'loss.png'); plt.close(); print('wrote', (OUT/'loss.png').as_posix())"),
]
def entry(number):
    _, command = commands[number-1]
    exec(command, globals())

def benchmark():
    rng = np.random.default_rng(0)
    big = pd.DataFrame({'group':rng.integers(0,100,size=1_000_000),'value':rng.normal(size=1_000_000)})
    con.register('big',big)
    p = big.groupby('group').value.mean().sort_index()
    d = con.sql('SELECT "group", avg(value) AS mean FROM big GROUP BY "group" ORDER BY "group"').df()['mean']
    np.testing.assert_allclose(p.to_numpy(),d.to_numpy(),rtol=1e-12,atol=1e-12)
    for label, call in [('pandas',lambda:big.groupby('group').value.mean()),('duckdb',lambda:con.sql('SELECT "group", avg(value) FROM big GROUP BY "group"').df())]:
        samples=[]
        for _ in range(5):
            start=time.perf_counter(); call(); samples.append(time.perf_counter()-start)
        print(f'{label} median_s={np.median(samples):.6f} rows={len(big)}')
    print('means agree within rtol=1e-12 atol=1e-12')
    for label, call in [('csv',lambda:pd.read_csv(OUT/'multi.csv')),('parquet',lambda:pd.read_parquet(OUT/'multi.parquet'))]:
        call(); samples=[]
        for _ in range(5):
            start=time.perf_counter(); call(); samples.append(time.perf_counter()-start)
        print(f'{label} warm_read_median_s={np.median(samples):.6f}')

def sqlite_demo():
    db=sqlite3.connect(':memory:')
    df.to_sql('metrics',db,index=False)
    print(db.execute('SELECT count(*) FROM metrics').fetchone())
    db.close()

if __name__=='__main__':
    if sys.argv[1]=='benchmark': benchmark()
    elif sys.argv[1]=='sqlite': sqlite_demo()
    else: entry(int(sys.argv[1]))
