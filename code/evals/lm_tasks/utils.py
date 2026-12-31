import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scorers import arithmetic

def process_results(doc,results): return {'acc':arithmetic(results[0],doc)}
