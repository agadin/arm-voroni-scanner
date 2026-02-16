# ARM Cast Generator

A 3D mesh processing pipeline that converts raw arm scans into printable orthopedic casts with breathable Voronoi perforations. Takes open or incomplete 3D scans and produces watertight, anatomically-fitted cast shells with organic lattice ribbing — ready for 3D printing.

## Pipeline

```
Load → Clean → Poisson Reconstruction → Voxel Shell → Voronoi Lattice → [Split] → Smooth → Export
```

1. **Load** — Import STL/OBJ/PLY mesh, normalize units to millimetres
2. **Clean** — Keep largest component, merge duplicates, remove degenerate faces, fix normals
3. **Poisson Reconstruction** — Build a watertight proxy surface from the noisy scan using Open3D
4. **Voxel Shell** — Voxelize the proxy, dilate outward with signed-distance expansion, apply clearance gap and wall thickness
5. **Voronoi Lattice** — Seed Voronoi cells on the shell surface with Lloyd relaxation, keep only cell boundaries as structural ribs, exclude perforations near rims and seams
6. **Split** *(optional)* — Cut into two clamshell halves with zip-tie nub attachment points
7. **Smooth & Export** — Laplacian smoothing, watertightness validation, binary STL export

## Installation

```bash
pip install -r requirements.txt
```

**Dependencies:** numpy, scipy, trimesh, open3d, scikit-image, pyvista, manifold3d

## Usage

### CLI

```bash
python make_cast.py --input arm_scan.stl --out cast.stl
```

With all options:

```bash
python make_cast.py \
  --input arm_scan.stl \
  --out cast.stl \
  --voxel_size 0.8 \
  --clearance 3.0 \
  --thickness 4.0 \
  --perf_spacing 12.0 \
  --rib_width 2.5 \
  --rim_band 15.0 \
  --seam_band 20.0 \
  --split \
  --view \
  --debug_dir debug/
```

### REST API (Flask)

```bash
pip install -r requirements-container.txt
gunicorn --bind 0.0.0.0:8080 --workers 1 --timeout 600 server:app
```

```bash
curl -X POST http://localhost:8080/process \
  -F "file=@arm_scan.stl" \
  -F "split=true" \
  -F "voxel_size=0.8" \
  -o cast.stl
```

### Web UI (Gradio)

```bash
pip install -r requirements-spaces.txt
python app.py
# Opens at http://localhost:7860
```

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `--voxel_size` | 0.8 mm | Voxel grid resolution (0.5–2.0) |
| `--clearance` | 3.0 mm | Gap between skin and cast interior |
| `--thickness` | 4.0 mm | Cast wall thickness |
| `--poisson_depth` | 9 | Octree depth for Poisson reconstruction (6–12) |
| `--crop_threshold` | 8.0 mm | Max distance to keep Poisson vertices |
| `--perf_spacing` | 12.0 mm | Voronoi cell center-to-center spacing |
| `--rib_width` | 2.5 mm | Voronoi rib thickness |
| `--rim_band` | 15.0 mm | Solid band at proximal/distal ends |
| `--seam_band` | 20.0 mm | Solid band along seam line |
| `--split` | off | Split into two halves with zip-tie nubs |
| `--nub_count` | 6 | Zip-tie nubs per split edge |
| `--view` | off | Open interactive 3D viewer after processing |
| `--debug_dir` | none | Save intermediate STLs for inspection |
| `--units` | mm | Input units (`mm` or `m`) |

## Docker

```bash
# Production (Flask API on port 8080)
docker build -f Dockerfile -t arm-cast-processor .
docker run -p 8080:8080 arm-cast-processor

# Hugging Face Spaces (Gradio on port 7860)
docker build -f Dockerfile.spaces -t arm-cast-generator:hf .
docker run -p 7860:7860 arm-cast-generator:hf
```

## Testing

```bash
pytest test_pipeline.py -v -s
```

Tests run through each pipeline stage against the included sample scan (`ben_shaw_hand_scale.stl`), verifying geometry invariants at every step.

## Project Structure

```
make_cast.py          CLI entrypoint
mesh_pipeline.py      Core pipeline (load → export)
server.py             Flask REST API
app.py                Gradio web UI
viewer.py             Interactive 3D visualization (PyVista)
test_pipeline.py      Integration tests
requirements.txt      Base Python dependencies
Dockerfile            Production container
Dockerfile.spaces     Hugging Face Spaces container
src/index.ts          Cloudflare Worker (container orchestration)
wrangler.jsonc        Cloudflare Workers config
```

## Deployment

The project includes Cloudflare Workers + Durable Objects configuration for serverless container orchestration. Deploy with:

```bash
npm install
npm run deploy
```
