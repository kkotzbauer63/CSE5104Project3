# CSE5104 Experiment Card in LaTeX

Edit the text, table values, legend, and page layout in experiment-card.tex. Keep the figures directory alongside it. The four PDF figures are vector assets exported from the saved project results.

From this directory, build with:

    latexmk -pdf experiment-card.tex

For Overleaf, upload this directory's contents or the source ZIP, select experiment-card.tex as the main document if needed, and use pdfLaTeX. No Python environment is needed to compile the card.

The benchmark, STP maps, and neighborhood failure panel use the 13-column matched analysis without `bwd01`. The STP maps and failure panel use the effective-input variant. To regenerate the failure panel, run `python -m supercell matched-sensitivity` from the project root and copy `results/matched_sensitivity/umap_neighbor_failures.pdf` to `figures/failure-cases.pdf` in this directory.
