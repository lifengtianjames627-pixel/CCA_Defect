# RCCA Defect Workflow

Job-pack builder for SQS → Metropolis aging → vacancy and SIA formation energies.
The Streamlit app writes scripts you run on a cluster. It does not run LAMMPS in the browser.

## Please cite

If you use the structure-search or SQS GUI ideas:

- **ICET-SQS / SimplySQS interface** — M. Lebeda et al., *SimplySQS: An automated and reproducible workflow for special quasirandom structure generation with ATAT*, Journal of Computational Science, 2026. GUI code: [bracerino/icet-sqs-gui](https://github.com/bracerino/icet-sqs-gui) (MIT). A copy of that app is kept in `legacy_icet_sqs/` with its original `LICENSE`.
- **ICET** — M. Ångqvist et al., *ICET – A Python library for constructing and sampling alloy cluster expansions*, Advanced Theory and Simulations **2**, 1900015 (2019).
- **COD** structures are [CC0](https://www.crystallography.net/cod/). **Materials Project** data, if you download it with your API key, is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

This repository's own `rcca_workflow/` and `gui/` code is MIT (`LICENSE`).

## Run the GUI

```bash
pip install -r requirements.txt
streamlit run gui/app.py
```

Materials Project search also needs `pip install mp-api pymatgen` and an API key. COD and MC3D use `requests`; MC3D CIF export needs `pymatgen` (already required via ASE's usual stack — install `pymatgen` if the CIF step complains).

