# Terminal fixture

Read this short introduction.

### 🧠 Think

Predict: will the command print 100 or 105?

Prediction: ____ (write it in your log before continuing)

### 🔬 Do

**[run here]**

```bash
python - <<'PY'
import os
from pathlib import Path
assert os.environ['OMP_NUM_THREADS'] == '4'
assert Path('work').is_dir()
print('value=105 exact=2 mismatch=20')
PY
```

```text
value=100 exact=2 mismatch=10
```

## Math and figure

Inline $\alpha_2$ and display math:

$$\frac{a}{b} + \mystery{x}$$

Four colour squares (not included in public edition)

### 🛠 Build

Done when this prints ok:

```bash
python -c "from pathlib import Path; assert 'Prediction: 105' in Path('work/chapters/ch99/log.md').read_text(); print('ok')"
```

### 📓 Act

Score your prediction. Attach the raw output and request a critique.
