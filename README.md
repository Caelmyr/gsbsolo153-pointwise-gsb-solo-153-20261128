# RingBench

RingBench is a local workbench for recording native end-grain and core photographs. Trace a radial line to see dark optical bands with observed lighter pixels on both ends, compare ring widths and their support, and carry a saved band into the existing **Ring boundary check** on a same-grid photograph. Other tools read bark margins, radial rays, visible splits, resin-colour departures and local contrast change after sanding.

```bash
docker compose up --build -d
```

Open [the local workbench](http://127.0.0.1:8201/) and choose **Open wood section RB-7**. The exercise images are explicitly synthetic. They illustrate original pixel coordinates and limited detector support. Record real end-grain, radial core or longitudinal captures with the camera scale and orientation.

## Conditioning mounting bench

The **Mounting bench** tab issues a mounting slip for a specimen rotated inside a fixed circular mount before conditioning. The bench ruler directions never rotate; the radial and tangential wood axes do. Enter the two calibrated length retention factors, the minimum ruler retention, and each fixed-angle bench ruler (horizontal at 0° plus the oblique station rulers). A plane decomposition predicts each ruler's post-conditioning length retention and, when the oblique stations cannot both be served, names a practical mounting angle, the station it serves and the ruler that remains unusable.

On return, mark the four numbered same-ruler origins and the radial grain-axis signature on the fixed-before and after-conditioning photographs. One plane affine transform (uniform scale and shear, never separate horizontal/vertical edge scaling) is fitted on three origins with the fourth held out against an entered displacement tolerance; orientation is checked modulo 180° against the slip. A slip only verifies when every signed ruler measures above its minimum, the orientation signature matches within the angular tolerance, and the fourth-origin residual is within tolerance. Missing evidence stays incomplete; a failed angle or ruler is recorded as a non-conformity for a retake.

Save native evidence and masks locally, verify saved findings, reproduce from captures, or export a verified survey archive and field report. Sighted dark bands are candidates. A captured band or estimated width alone does not establish a calendar year. [Historic England tree-ring dating guidance](https://historicengland.org.uk/images-books/publications/dendrochronology-guidelines/dendrochronology-pdf/)
