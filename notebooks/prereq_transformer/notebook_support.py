"""Show and execute exact reusable definition cells; never import the paper model."""
import json
import html
from pathlib import Path

HERE=Path(__file__).resolve().parent


def reuse_stage(filename, names, namespace):
    """Display exact origin/cell/source (printed outside IPython), then execute it."""
    record=json.loads((HERE/filename).read_text())
    wanted=set(names)
    found=set()
    for cell in record['cells']:
        exports=set(cell.get('metadata',{}).get('exports',[]))
        if exports & wanted:
            source=''.join(cell['source'])
            label=f"{filename}, teaching cell {cell['id']}: {', '.join(sorted(exports))}"
            try:
                from IPython import get_ipython
                if get_ipython() is None:
                    raise ImportError("not running inside IPython")
                from IPython.display import HTML, display
                display(HTML('<details><summary>'+html.escape(label)+'</summary><pre>'+html.escape(source)+'</pre></details>'))
            except ImportError:
                print(f"\n# {label}\n{source}")
            exec(compile(source,f"{filename}:{cell['id']}",'exec'),namespace)
            found |= exports & wanted
    if found != wanted:
        raise ValueError(f'missing visible definitions: {wanted-found}')
