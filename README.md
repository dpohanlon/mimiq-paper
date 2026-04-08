# MIMIQ paper results

This repository contains the code required to reproduce the results of the paper 'Fast mutual information calculation and significance testing for
single-cell RNA sequencing analysis using MIMIQ'.

* `chi2_tests.py` contains code to reproduce the type 1 error and statistical power studies in Figure 2.
* `fast_mi_plots.py` contains code to reproduce the accuracy benchmarks between MIMIQ and the other methods in Figure 3. This requires the code from [pyFastGeneMI](https://github.com/dpohanlon/pyfastgenemi).
* `fast_mi_timing.py` contains the timing benchmark code to reproduce Figure 4. This requires the code from [pyFastGeneMI](https://github.com/dpohanlon/pyfastgenemi).
* `mi_data.py` contains code to reproduce the box plot in Figure 5, with outputs from `meyer_conditions.py`
* `yoshida_conditions.py`contains code to reproduce the scatter plots of mutual information versus log p-value in Figure 5, and the analysis in Figure 6. This requires the input AnnData files from [Yoshida, et. al](https://www.nature.com/articles/s41586-021-04345-x).
