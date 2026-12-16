# Third-party software and adaptations

The statistical and classification analyses start from graph measures derived in a separate MATLAB pipeline. This repository does not distribute the upstream MATLAB implementations or their modified copies.

## ComBat harmonization

The study pipeline called `combat_ref.m` on functional connectivity values before graph construction. Site was the batch variable, with CocoPsy as the reference site. The model preserved group, age and sex effects.

The available calling script identifies the function and its arguments. The original source, author, version, license and any local changes to this implementation remain unverified.

## ModuleGraphTB

The main graph analysis called `MG_M01_ModuleGraph_Calc` with relative thresholding. A local derivative credits **Yosuke Morishima** for the original function and dates it to 9 November 2023. This date refers to the function. The toolbox release and license remain unverified.

| Local adaptation | Change and scope |
| --- | --- |
| `MG_P02_Scrubbing_1f1b_GSfix.m` | Applied the same band-pass filter to the global signal and ROI time series before partial correlation. Redirected output to a specified folder. |
| `MG_M01_ModuleGraph_Calc_noSW.m` | A separate network specificity analysis skipped small-worldness computation and stored NaN for that output. The main graph script called the original function. |

The MATLAB scripts also reference SPM and the Brain Connectivity Toolbox (folder dated 2019-03-03).
