# RingBench

RingBench is a local workbench for recording native end-grain and core photographs. Trace a radial line to see dark optical bands with observed lighter pixels on both ends, compare ring widths and their support, and carry a saved band into the existing **Ring boundary check** on a same-grid photograph. Other tools read bark margins, radial rays, visible splits, resin-colour departures and local contrast change after sanding.

```bash
docker compose up --build -d
```

Open [the local workbench](http://127.0.0.1:8201/) and choose **Open wood section RB-7**. The exercise images are explicitly synthetic. They illustrate original pixel coordinates and limited detector support. Record real end-grain, radial core or longitudinal captures with the camera scale and orientation.

Save native evidence and masks locally, verify saved findings, reproduce from captures, or export a verified survey archive and field report. Sighted dark bands are candidates. A captured band or estimated width alone does not establish a calendar year. [Historic England tree-ring dating guidance](https://historicengland.org.uk/images-books/publications/dendrochronology-guidelines/dendrochronology-pdf/)

**Adjacent fragment overlap** pairs two same-scale scans of one sample. Take the first as the anchor and enter the second's two measured whole-pixel horizontal positions as `{"candidates": [x1, x2]}`. Each candidate is assembled with the existing pairing and conflict threshold, and both must meet the required paired original pixel count and maximum conflict share; otherwise the measurement stops. With two qualifying candidates, the `Candidate preference` control switches between *Keep the most original pairs* and *Keep the fewest conflicts*. The adopted candidate's position and counts are saved with the finding.

**Paired image luminance** can then select that saved overlap finding; its adopted second-fragment position becomes the registration offset. Draw a rectangle (two opposite corners) around the narrow slit: it must span an odd number of original columns. With no polygon drawn, the rectangle is the comparison area. The slit stands only when every covered row has a native paired measurement in the rectangle's central original column. Measured side columns, or a single-photo fill in an assembled view, cannot substitute for a missing centre-column source pair.
