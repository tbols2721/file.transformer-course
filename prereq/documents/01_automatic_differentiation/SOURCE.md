# Primary source and recreation boundary

Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul, and Jeffrey Mark Siskind. **Automatic Differentiation in Machine Learning: a Survey.** *Journal of Machine Learning Research* 18(153):1–43, 2018. [JMLR landing page](https://jmlr.org/papers/v18/17-468.html), [publisher PDF](https://jmlr.org/papers/volume18/17-468/17-468.pdf).

Verified against the publisher on **2026-10-04**: Table 2 on printed page 10 (PDF index 9), and Table 3 on printed page 13 (PDF index 12). The target is their elementary-function example at `(x1,x2)=(2,5)`. Table 2 selects the first input's tangent; Table 3 accumulates both input adjoints. The printed output `11.652` and adjoints `5.5`, `1.716` are rounded displays.

The PDF's first page credits copyright © 2018 to the four authors and states **CC BY 4.0**. [License](https://creativecommons.org/licenses/by/4.0/), [legal code](https://creativecommons.org/licenses/by/4.0/legalcode). The authors and JMLR do not endorse this recreation.

This directory contains original Python and explanations. It retains the target function and node convention, while adding another basis direction, a mixed direction, scaled reverse seeds, validation, finite differences, and an intentional failure control. It does not copy the full paper or recreate its other tables, benchmarks, historical survey, implementations, or performance claims. [PROTOCOL.md](PROTOCOL.md) fixes the local experiment; REPORT.md (not included in public edition) records observed results.
