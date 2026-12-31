# Figure caption contract

**Message:** [one bounded observation, not a causal claim beyond the design].
**Object and conditions:** [model, data, split, budget and comparison].
**Encoding:** x = [quantity and unit]; y = [quantity and unit]; [markers, colours,
lines and panels]. [State log scales and normalization.]
**Aggregation:** [unit of replication, number of independent runs, estimator].
**Uncertainty:** [SD / SE / interval method and level, or unavailable and why].
**Boundary:** [what this figure cannot establish].
**Provenance:** [raw records, plotting command, source version].

Remove these prompts after filling them. Read the caption without nearby prose;
then check that the visible marks actually encode the stated quantities.

## Optional LaTeX teaching document

Expected, not compiled in the author environment (no TeX engine installed).
Copy the code block to a reader-owned `main.tex` beside a `figures/` directory
containing the demo exports. It demonstrates packages, not venue compliance.
The table values are the constructed demo's output, not research results.

```latex
\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{booktabs}
\usepackage{siunitx}
\usepackage[ruled,vlined]{algorithm2e}
\usepackage{subcaption}
\usepackage{hyperref}
\usepackage{cleveref}
\hypersetup{pdftitle={Constructed figure audit},pdfauthor={Anonymous}}
\title{Constructed figure audit}
\author{Anonymous}
\date{}
\begin{document}
\maketitle
\Cref{fig:pair} compares two presentations of the same observations.
\begin{figure}[t]
\centering
\begin{subfigure}{.48\linewidth}
\includegraphics[width=\linewidth]{figures/01_labels_bad.pdf}
\caption{Constructed missing-label failure.}
\end{subfigure}\hfill
\begin{subfigure}{.48\linewidth}
\includegraphics[width=\linewidth]{figures/01_labels_fixed.pdf}
\caption{Labels and redundant series identities.}
\end{subfigure}
\caption{Presentation comparison. The display's source is identified by the
demo provenance file. No comprehension result is claimed.}
\label{fig:pair}
\end{figure}
\begin{table}[t]
\centering
\caption{Constructed teaching observations. Mean and sample SD across the
generated seeds; no significance claim is made.}
\label{tab:constructed}
\begin{tabular}{l S[table-format=1.4] S[table-format=1.4]}
\toprule
Configuration & {Mean loss} & {Sample SD} \\
\midrule
A & 2.9150 & 0.0749 \\
B & 3.0004 & 0.0978 \\
\bottomrule
\end{tabular}
\end{table}
\begin{algorithm}[t]
\caption{Audit a manuscript package}
\KwIn{Draft, bibliography, referenced figures, optional PDF}
\KwOut{Issues and manual-review notes}
Read the draft and resolve referenced assets\;
Check bibliography fields and anonymity cues\;
Inspect available figure metadata\;
\If{a PDF is supplied}{Inspect total page count and metadata\;}
Return issues without certifying scientific validity\;
\end{algorithm}
\section{Checklist}
This document is a typesetting example, not a completed venue checklist.
\end{document}
```
