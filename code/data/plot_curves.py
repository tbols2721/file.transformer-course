"""Plot preserved observations without training; separate incompatible token units."""
import argparse,json,re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("work/chapters/ch39/figures"))
    args=parser.parse_args()
    root=Path('work/chapters/ch39'); fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,name,title in zip(axes[:2],['paper_control','wikitext'],['Paper control: WikiText BPE','WikiText: same BPE and GPT']):
        records=[json.loads(s) for s in (root/name/'metrics.jsonl').read_text().splitlines()]
        for field,label in [('train_loss','train fixed windows'),('val_loss','validation fixed windows')]:
            ax.plot([r['step'] for r in records],[r[field] for r in records],marker='o',label=label)
        ax.set(title=title,xlabel='optimizer steps',ylabel='mean loss (nats / subword token)'); ax.legend(fontsize=8)
        first,last=records[0],records[-1]
        print(name,'steps',last['step'],'initial_val',round(first['val_loss'],4),'final_train',round(last['train_loss'],4),'final_val',round(last['val_loss'],4),'final_ppl',round(last['perplexity'],2))
    rows=[]
    for line in (root/'paper_curve.log').read_text().splitlines():
        columns=line.split(); rows.append(tuple(map(float,columns[:3])))
    for i,label in [(1,'train'),(2,'validation')]: axes[2].plot([r[0] for r in rows],[r[i] for r in rows],marker='o',label=label)
    axes[2].set(title='Historical Ch19 lab: character units',xlabel='optimizer steps',ylabel='mean loss (nats / character)'); axes[2].legend(fontsize=8)
    path=args.out/'39_data_curves.png';path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=150);plt.close(fig)
    print('saved',path)
if __name__=='__main__': main()
