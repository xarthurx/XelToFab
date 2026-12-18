# PROGRESS.md

Session log of learnings, failures, solutions discovered, and context gathered during work on the XelToFab project.

---

## Accumulated Project Wisdom

### 2026-04-22 — extrude_2d Traced Binary Mask Instead of Continuous Field

**Problem:** Extruded meshes produced by `extrude_2d` showed pronounced staircase zigzag on any sidewall not aligned with the pixel grid. Docs images revealed jagged oblique walls despite the mesh being mathematically watertight.

**Root cause:** `_trace_contours` ran `skimage.measure.find_contours` on the boolean binary mask at iso=0.5. Because the binary only has values 0 or 1, the zero-iso lies exactly at pixel edges — all sub-pixel information from the original continuous field (and any `smooth_sigma`) was thrown away by the threshold step before tracing. The main pipeline (`extract.py::_extract_2d`) already traces the continuous field directly, so the staircase artifact was unique to `extrude_2d`.

**Resolution:** Added `_build_signed_field(field, binary, *, field_type, level, smooth_sigma)` which rebuilds the continuous signed field (positive inside, zero on boundary) and selectively clamps only the regions that the cleanup steps (`fill_holes`, `min_component_area`) actively removed — leaving natural boundaries symmetric so a solid binary block still traces at integer pixel boundaries. `_trace_contours` now dispatches on dtype: bool → old pixel-aligned behavior (kept for existing tests), float → zero-iso on the signed field with sub-pixel precision. `extrude_2d` uses the float path. All 269 tests still pass. Fix: `a31d6a1`.

**Prevention:** When a tracer operates on a thresholded mask, it should either be documented as pixel-aligned OR operate on the continuous pre-threshold field. The choice is not neutral — any oblique geometry inherits the tracer's sampling. Cross-check new modules that trace iso-surfaces against the established pipeline: if the main pipeline uses continuous tracing, a new path should too unless there's an explicit reason to diverge.

---

### 2026-04-15 — SDF→Density Converter Added

**Problem:** Third-party consumers (EngiBench and density-only TO solvers) needed to feed SDF arrays into the density-mode pipeline, but no explicit conversion utility existed. Callers had to hand-roll thresholds, risking inconsistent iso-surface conventions.

**Root cause:** The library treated density and SDF as parallel input types, routed via `PipelineParams.field_type`, with no bridge utility between them.

**Resolution:** Added `src/xeltofab/convert.py` exposing three converters — `heaviside` (binary, 0.5 at iso-level), `linear_ramp` (default, compact support), `sigmoid` (smooth, delegates to `scipy.special.expit`) — plus a `sdf_to_density(method=...)` dispatcher. All four are exported from the top-level package. Shared invariant: `sdf == level → density == 0.5` for all three methods, so `extract(iso=0.5)` is self-consistent. An integration test verifies sphere SDF → linear density → `process(direct_extraction=True)` yields a valid mesh. Fix: `e97e475`.

**Prevention:** Pre-code Codex review caught three bugs before a line of code was written: a Heaviside contract inconsistency (tests disagreed with design summary), a sigmoid numerical-stability bug (piecewise branches were swapped, would have produced NaN for large inputs), and two documentation dead-ends against stale file layouts. Lesson: when introducing a public API, run a plan-level review *before* writing tests — the cost is small, the rework avoided is larger than it looks.

---

### 2026-04-08 — Branding, Icons, Citation Page, and Metadata

**What:** Added complete branding/icon set (favicon SVG+ICO, apple-icon, opengraph image, nav icon), citation page with BibTeX entry, "Cite" nav link, and publisher metadata. Cleaned up unused draft SVGs and moved source images to `data/`.

**Decisions:**
- Nav icon SVG uses `fill="currentColor"` for automatic light/dark theme adaptation.
- Favicon SVG uses `paint-order: stroke` for white halo on dark tabs (avoids duplicating path data).
- Source images (opengraph originals, xtf_icon.jpg) stored in `data/`, not committed under `app/`.
- Citation uses GitHub URL only (no Zenodo DOI); JOSS paper deferred until tool is mature.
- Version bump checklist now includes `citation.mdx` BibTeX entry (documented in CLAUDE.md).

**Fix:** `d28adf2`

---

### 2026-03-24 — Docs Introduction Omitted SDF Intake Path

**Problem:** The introduction page's `What it does` section described only grid-based scalar-field processing, even though the docs and pipeline diagram now expose `process_from_sdf()` for callable SDF inputs.

**Root cause:** The introductory copy was written around the original field-only narrative and was not updated when the optional SDF intake path was added to the docs and diagram.

**Resolution:** Updated `website/content/docs/index.mdx` to mention optional SDF evaluation explicitly, and updated the `pipeline-flow.png` captioning/alt text in both `website/content/docs/index.mdx` and `website/content/docs/guides/pipeline-overview.mdx` so the prose matches the diagram. Fix: uncommitted working tree

**Prevention:** When adding a new pipeline entry path or branch to documentation diagrams, audit the adjacent overview copy and every page embedding the figure so text, alt text, and visuals stay in sync.

### 2026-02-24 — MVP Pipeline Implementation

**Problem:** scikit-image `binary_opening`, `binary_closing`, and `remove_small_objects(min_size=)` are deprecated (v0.26+, removed in v0.28).

**Root cause:** Plan was written against older scikit-image API.

**Resolution:** Used `opening`/`closing` from `skimage.morphology` and `max_size=` parameter for `remove_small_objects`. Fix: `3ee48f5`

**Prevention:** Always check for deprecation warnings during initial test runs (`-W error::FutureWarning`).

---

### 2026-02-24 — EngiBench Dataset Integration

**Problem:** Plan assumed dataset at `EngiBench/Beams2D` on HuggingFace, which doesn't exist.

**Root cause:** The actual EngiBench datasets are published under the `IDEALLab` organization (e.g., `IDEALLab/beams_2d_25_50_v0`) and use `optimal_design` as the column key (not `design`).

**Resolution:** Explored HuggingFace API to find actual dataset IDs and column names. Updated `load_engibench()` to accept full `dataset_id` and configurable `design_key`. Fix: `bd65188`

**Prevention:** When integrating with external data sources, always probe the actual API/schema before implementing — don't trust plan assumptions about third-party data formats.

---

### 2026-02-24 — Code Review: Taubin Lambda Default Destroys Meshes

**Problem:** `taubin_pass_band=0.1` was passed as `lamb` to `trimesh.smoothing.filter_taubin()`. This is the shrinkage factor, not a pass-band frequency. With `lamb=0.1` and trimesh's default `nu=0.5`, the Taubin constraint `0 < 1/λ - 1/ν < 0.1` evaluates to 8.0 — massively violated. A sphere's volume went from 1555 to -1159 (inverted faces).

**Root cause:** The plan conflated "pass band" (a frequency-domain concept) with the `lamb` shrinkage parameter. The test only checked that vertices changed, not that the result was geometrically valid.

**Resolution:** Renamed to `taubin_lambda`, changed default to `0.5` (trimesh's own default). Added `test_smooth_3d_preserves_volume` asserting volume ratio > 0.9. Fix: `22ac85e`

**Prevention:** When wrapping a library's smoothing/filtering function, verify parameter semantics against the library's own defaults — don't invent parameter names that imply different semantics. Always test geometric validity (volume, orientation), not just "something changed."

---

### 2026-02-24 — Code Review: Test Infrastructure Issues

**Problem:** (1) Test fixtures (`_make_2d_circle`, `_make_3d_sphere`) duplicated across 4 test files. (2) Matplotlib `Agg` backend set via module-level `matplotlib.use("Agg")` in `test_viz.py` — fragile if import order changes. (3) No tests for error paths (extract without preprocess, save_mesh on 2D, CLI 2D process). (4) `plot_comparison_3d` code path with `ax2.remove()` was untested. (5) CLI leaked matplotlib figures (no `plt.close`).

**Root cause:** Parallel session followed the plan's test code verbatim without consolidating shared helpers or adding negative tests.

**Resolution:** Created `tests/conftest.py` with shared fixtures and Agg backend. Added 7 edge-case tests. Added `plt.close(fig)` in CLI. Wrapped `save_mesh` errors with `click.ClickException`. Fix: `22ac85e`

**Prevention:** When writing tests via TDD: (1) create `conftest.py` with shared fixtures from the start, (2) always test error/guard paths, not just happy paths, (3) set matplotlib backend in conftest, not per-file, (4) close figures after saving in CLI code.

---

### 2026-02-25 — Multi-Format I/O: TYPE_CHECKING Guard on Runtime Type Alias

**Problem:** `LoaderFunc` type alias in `loaders/__init__.py` used `Callable` under `TYPE_CHECKING` guard, but the alias was evaluated at runtime (used in function signatures).

**Root cause:** Plan placed `Callable` import inside `if TYPE_CHECKING:` block — correct for annotations-only usage but not for runtime type aliases.

**Resolution:** Moved `from collections.abc import Callable` to unconditional import. Fix: `004366a`

**Prevention:** Type aliases used at runtime (not just in annotations) must import their components unconditionally, not under `TYPE_CHECKING`.

---

### 2026-02-25 — Multi-Format I/O: VTK Cell Data Ordering

**Problem:** VTK loader test compared `result.ravel()` against original flat density array, but VTK stores cell data in Fortran (column-major) order while numpy's `ravel()` default is C (row-major).

**Root cause:** Test assumed flat data ordering would be preserved through reshape+transpose. The loader correctly restructures data to C-order spatial layout, but the flat representations differ.

**Resolution:** Changed test assertion to use `result.ravel(order="F")` for comparison against the original VTK-ordered density. Fix: `e5f9858`

**Prevention:** When testing VTK data roundtrips, always account for VTK's Fortran-like cell ordering. Use `order="F"` for ravel comparisons or compare spatial indexing directly.

---

### 2026-02-25 — Code Review: 6 Loader Bugs (Codex Review)

**Problem:** External code review (Codex) identified 6 bugs across 4 loader files:
1. **(High)** XDMF loader iterated all `DataItem` elements globally; geometry DataItems (under `Geometry`) appear before density Attributes, silently returning coordinates.
2. **(High)** VTK loader always reshaped using cell dimensions, but `_find_density_field` could return point_data arrays (n_points ≠ n_cells), causing a crash.
3. **(Medium)** CLI `process`/`viz` only caught `ValueError`/`ImportError`, letting `KeyError` from `--field-name` miss bubble out as a raw traceback.
4. **(Medium)** `numpy_loader.py` checked `path.suffix == ".npz"` case-sensitively. Since `resolve_loader()` lowercases extensions, `.NPZ` dispatched correctly but the npz branch was skipped, returning an `NpzFile` object instead of `ndarray`.
5. **(Medium)** XDMF parser used literal tag names (`"DataItem"`, `"Attribute"`); XML namespaces prefix these, causing no matches.
6. **(Medium)** XDMF `partition(":")` split Windows drive-letter paths (`C:/dir/file.h5:/density`) at the wrong colon.

**Root cause:** Each bug was a missed edge case in the original implementation plan — no tests covered these paths.

**Resolution:**
- Issue 1: Rewrote `_load_xdmf` to iterate only `Attribute` elements, then find child DataItems. Added `_strip_ns()` helper (also fixes issue 5).
- Issue 2: `_find_density_field` now returns `is_cell_data` flag; `_grid_dimensions` takes `cell` kwarg to return node or cell dims appropriately.
- Issue 3: Added `KeyError` to CLI except clauses.
- Issue 4: Changed to `path.suffix.lower() == ".npz"`.
- Issue 5: `_strip_ns()` strips `{namespace}` prefix from XML tags before comparison.
- Issue 6: Changed `partition(":")` to `rpartition(":")` via `_parse_hdf_ref()` helper.
- Added 4 regression tests covering all 6 issues.

**Prevention:** For file format loaders: (1) always test with realistic multi-element files (geometry + density), not just minimal single-field files; (2) normalize case at the point of comparison, not just at dispatch; (3) catch all exception types loaders can raise in CLI wrappers; (4) use `rpartition` for path-like splits that may contain the delimiter in the prefix; (5) never match XML tag names literally — always handle namespaces.

---

### 2026-03-09 — Trimesh Vertex Merging Breaks Face Indices in smooth()

**Problem:** `smooth()` created a `trimesh.Trimesh` with default `process=True`, which calls `merge_vertices()` and can reduce vertex count. The smoothed vertices were saved but faces were not updated, leaving stale indices. When `save_mesh()` then created a new Trimesh from smoothed_vertices + original faces, face indices were out of bounds → `IndexError`.

**Root cause:** `trimesh.Trimesh()` with default `process=True` merges duplicate/close vertices and reindexes faces. The `smooth()` function only saved `mesh.vertices` but not `mesh.faces`, so `state.faces` still had pre-merge indices.

**Resolution:** Pass `process=False` to `trimesh.Trimesh()` in `smooth()`. Taubin smoothing only needs topology, not a processed mesh. Fix: `c2e43c6`

**Prevention:** When constructing trimesh meshes for intermediate operations (smoothing, analysis), always use `process=False` unless you explicitly need vertex merging. If `process=True` is used, save both updated vertices AND updated faces.

---

### 2026-03-09 — CLI Defeats PipelineParams Smart Defaults via Explicit Params

**Problem:** CLI commands always passed `smooth_sigma=sigma` and `direct_extraction=direct` to `PipelineParams()`, even when using Click defaults. Pydantic's `model_fields_set` saw these as "explicitly set" and the `apply_field_type_defaults` validator skipped them. Result: `--field-type sdf` ran with `smooth_sigma=1.0` and `direct_extraction=False` instead of the intended SDF defaults.

**Root cause:** Click always provides default values for all options. Passing them directly to PipelineParams made defaults indistinguishable from user-specified values.

**Resolution:** Used `ctx.get_parameter_source()` to detect whether `--sigma` and `--direct` were explicitly provided on the command line. Only pass explicitly-set values to PipelineParams, allowing the model_validator's smart defaults to apply. Extracted `_build_params()` helper shared by both `process_cmd` and `viz`. Fix: `c2e43c6`

**Prevention:** When CLI options map to model fields that have smart defaults based on `model_fields_set`, use Click's `ctx.get_parameter_source(param_name) == ParameterSource.COMMANDLINE` to distinguish user input from Click defaults. Never blindly forward all Click defaults to Pydantic models that use `model_fields_set` for conditional logic.

---

### 2026-03-09 — pymeshlab Remeshing Degrades Mesh Quality

**Problem:** Plan specified `meshing_isotropic_explicit_remeshing` and `meshing_close_holes` for Tier 2 quality improvement. Neither filter is available in pymeshlab 2025.7. The alternative `generate_resampled_uniform_mesh` (Poisson-based surface reconstruction) produced degenerate triangles: synthetic sphere min angle dropped from 30.4° to 0.3°, aspect ratio mean jumped from 1.20 to 4.50.

**Root cause:** pymeshlab 2025.7 ships a reduced filter set. GPU-dependent plugins fail to load in WSL2 (missing `libOpenGL.so.0`), and some filters (including the critical remeshing and hole-closing ones) are simply absent from the build.

**Resolution:** Disabled remeshing by default (`remesh=False` in `PipelineParams`). Repair is enabled (harmless no-op on clean meshes). The remesh module remains available for opt-in experimentation.

**Prevention:** When depending on specific library filters, verify availability at implementation time (not just planning time) by introspecting the actual installed API. Plan should have included a `pytest.importorskip` + filter availability check as a prerequisite step.

---

### 2026-03-09 — Benchmark Baseline and best_vertices Refactoring

**What:** Created `scripts/benchmark_baseline.py` to capture mesh quality metrics (aspect ratio, min angle, scaled Jacobian) and visualizations across 8 models (EngiBench 3D, Corner-Based TO, EngiBench 2D, synthetic). Added Corner-Based TO dataset (2 files from Bielecki et al.). Baseline results in `benchmarks/baseline/`.

**Key baseline findings:** Real TO models have poor minimum angles (0.5°–3.2°) and none are watertight — clear targets for Tier 2 quality improvements.

**Refactoring:** Added `best_vertices` property to `PipelineState` to eliminate the duplicated `smoothed_vertices if ... else vertices` pattern across 5 locations (io.py, viz.py, benchmark). Extracted `_to_pyvista()` helper to avoid double PolyData construction. Used modern `cell_quality()` API instead of deprecated `compute_cell_quality()`.

**Fix:** `3be9dc4`

---

### 2026-03-10 — pymeshlab Plugins Fail on WSL2 Due to Missing libOpenGL

**Problem:** pymeshlab 2025.7's `meshing_isotropic_explicit_remeshing` and `meshing_close_holes`
filters were unavailable. The fallback `generate_resampled_uniform_mesh` produced degenerate
triangles (min angle dropped from 30° to 0.3° on sphere).

**Root cause:** These filters live in `libfilter_meshing.so`, which requires `libOpenGL.so.0`.
On WSL2 without `libopengl0` installed, the plugin silently fails to load. pymeshlab does not
error — it just omits the filters from its registry.

**Resolution:** Replaced pymeshlab remeshing with `gpytoolbox.remesh_botsch` (Botsch & Kobbelt
algorithm). gpytoolbox is a pure C++/Python library with no OpenGL dependency. Kept pymeshlab
for repair operations (non-manifold fix, duplicate removal) which use core plugins unaffected
by the OpenGL issue.

**Prevention:** When depending on pymeshlab filters, verify they exist at runtime with
`hasattr(ms, 'filter_name')` or try/except. Document which filters require which plugins.
For headless/WSL environments, prefer libraries without GUI framework dependencies.

---

### 2026-03-10 — Boundary Triangles Limit Worst-Case Mesh Quality Metrics

**Problem:** After remeshing, FEA worst-case metrics (min angle, max aspect ratio) showed no
improvement on TO models. Mean/median metrics improved dramatically.

**Root cause:** All degenerate triangles are at domain boundary edges — where marching cubes
clips the isosurface at grid boundaries. The Botsch & Kobbelt algorithm correctly preserves
boundary vertices and edges, so these triangles remain unchanged.

**Resolution:** Accepted as inherent limitation of voxel-based extraction. After remeshing,
99.6% of faces meet FEA quality targets (min angle >20°). Boundary faces are typically
constrained in FEA anyway. Documented in quality log.

**Prevention:** Report median/percentile quality metrics alongside worst-case. When interpreting
mesh quality, distinguish boundary vs interior faces.

---

### 2026-03-10 — Bilateral Mesh Filter: Fleishman Normal-Displacement Fails on Coarse Meshes

**Problem:** Initial bilateral filter implementation (Fleishman et al. 2003) displaced vertices only along normals based on neighbor heights above the tangent plane. This failed: (1) on convex surfaces all heights are negative → systematic inward drift → 20% volume loss; (2) tangential noise is not corrected at all; (3) on coarse meshes with few neighbors per vertex, the filter offered no advantage over Taubin.

**Root cause:** Fleishman's method assumes dense tessellation and primarily addresses normal-direction noise. Marching cubes meshes have isotropic staircase noise (both normal and tangential), and our test meshes have relatively few vertices per local neighborhood.

**Resolution:** Switched to normal-similarity bilateral filtering — standard Laplacian-style displacement weighted by spatial distance × normal similarity. Added per-iteration volume correction (uniform scaling to match original volume) to counter inherent shrinkage. This correctly reduces displacement at feature edges (where neighbor normals diverge) while smoothing flat regions normally.

**Prevention:** When implementing a mesh processing algorithm from a specific paper, verify that its assumptions (mesh density, noise model, neighborhood size) match the actual input data. Test on representative meshes, not just synthetic primitives.

---

### 2026-03-10 — Website Documentation Illustrations (Tier 1)

**Problem:** 16 of 17 website doc pages were text-only, making conceptual content (pipeline architecture, field types, parameters, quality metrics) hard to understand without visuals.

**Resolution:** Created `scripts/generate_doc_images.py` — a reproducible script generating 7 PNG images via matplotlib/pyvista for the 4 Tier 1 guide pages:
- Pipeline flow diagram (monochromatic blue palette)
- Pipeline stages progression (corner 3D model)
- Field types comparison (density vs SDF, 1×2)
- 3 parameter sensitivity strips (threshold, sigma, taubin — separate images per section)
- Quality metrics composite (scaled Jacobian heatmap + histogram)

Images embedded in MDX pages via `<img>` tags. Supports `--only NAME` for selective regeneration.

**Prevention:** For matplotlib figure layout, always use `fig.text()` with explicit coordinates for multi-panel titles instead of `ax.set_title()` — the latter positions relative to each subplot's bounding box, which varies between image types (imshow vs screenshot), causing misalignment.

---

### 2026-03-11 — Website Documentation Illustrations (Tier 2)

**Problem:** Getting Started pages (index, quick-start) had no visual content, making it hard for new users to understand what the tool produces before running code.

**Resolution:** Extended `scripts/generate_doc_images.py` with 3 new generators for the Getting Started section:
- Hero overview (index): density field → XelToFab → triangle mesh side-by-side
- 2D comparison (quick-start): input field vs extracted contours
- Smoothing comparison (quick-start): Taubin vs bilateral on corner model

Images output to `website/public/images/getting-started/` and embedded in MDX pages. Installation page skipped (purely textual content).

**Prevention:** When placing centered labels between matplotlib subplots, `fig.text(0.5, 0.5, ...)` in figure coordinates requires visual tuning after `tight_layout()` — the exact center depends on colorbar presence and axis padding. Always generate and inspect before committing.

---

### 2026-03-11 — Duplicated Shiki Theme Config in Website

**Problem:** Changed the code block Shiki theme in `source.config.ts` (fumadocs global config), but the homepage still showed the old theme. This happened twice (first with the original setup, then again when switching to `ayu-light`).

**Root cause:** The homepage (`app/(home)/page.tsx`) uses a standalone `codeToHtml()` call with its own hardcoded `themes: { light: ..., dark: ... }` object, completely independent of the fumadocs `rehypeCodeOptions` in `source.config.ts`. Two sources of truth for the same setting.

**Resolution:** Updated both locations to use `ayu-light`. Files: `website/source.config.ts` (line 23) and `website/app/(home)/page.tsx` (line 40).

**Prevention:** When changing site-wide visual settings (themes, fonts, colors), grep for all occurrences of the current value across the website directory — don't assume a single config file controls everything. Fumadocs' `rehypeCodeOptions` only applies to MDX content, not standalone `codeToHtml()` calls in page components.

---

### 2026-04-21 — 2D Fields Had No Fabrication Output Path

**Problem:** The repo could extract 2D marching-squares contours, but it had no supported path from a 2D density/SDF field to a fabrication-ready 3D mesh. EngiBench Beams2D-style inputs stopped at contours instead of producing STL/OBJ output.

**Root cause:** The original pipeline architecture treated 2D extraction as a terminal contour artifact, and there was no standalone extrusion surface bridging 2D fields into the existing mesh export workflow.

**Resolution:** Added a standalone `extrude_2d()` API plus `xtf extrude` CLI command, backed by binary cleanup, contour tracing, polygonization with hole preservation, earcut cap triangulation, and prism mesh assembly. Also added regression/property/fixture/CLI coverage. Fix: `9e2c69b`.

**Prevention:** `extrude_2d` is the canonical 2D print path. If `preprocess.py` changes shared density-cleanup behavior, update `_build_binary` and the preprocess parity test in the same change. After shapely cleanup/clipping, normalize polygon winding before using ring orientation for 3D face emission.

---

### 2026-04-21 — `python -m xeltofab.cli` Did Not Run the Click App

**Problem:** Direct module invocation (`python -m xeltofab.cli extrude ...`) exited without creating output, even though the installed `xtf` console script worked.

**Root cause:** `src/xeltofab/cli.py` defined the Click group and subcommands but had no `if __name__ == "__main__": main()` guard, so running the module executed only definitions.

**Resolution:** Added the missing module-entry guard and a regression test covering `python -m xeltofab.cli extrude ...`. Fix: `df74c99`.

**Prevention:** Any CLI module that is expected to work both as a console script target and via `python -m ...` needs an explicit `__main__` handoff plus a regression test for module invocation.

---

### 2026-04-22 — GitHub Actions Still Pinned Node 20-Era Action Versions

**Problem:** CI/release workflows emitted GitHub's Node.js 20 deprecation warning because several actions were still pinned to versions that default to the older JavaScript runtime and will be forced onto Node.js 24 on 2026-06-02.

**Root cause:** Workflow maintenance lagged behind upstream action major releases. `actions/checkout@v4`, `astral-sh/setup-uv@v4`, and `actions/upload-artifact@v4` were still in use, and the publish workflow still paired that surface with `actions/download-artifact@v4`.

**Resolution:** Updated workflow pins to Node 24-ready refs: `actions/checkout@v6`, `astral-sh/setup-uv@v8.0.0`, `actions/upload-artifact@v7`, and `actions/download-artifact@v8`. A follow-up GitHub run showed that `astral-sh/setup-uv` exposes an exact `v8.0.0` tag but not a moving `v8` major alias, so the workflow was corrected to the exact tag. Verified the remaining action refs in `.github/workflows` and left `oven-sh/setup-bun@v2` and `pypa/gh-action-pypi-publish@release/v1` unchanged because they were not part of the Node 20 warning surface. Fix: uncommitted working tree

**Prevention:** When GitHub announces runtime deprecations, scan every `uses:` ref under `.github/workflows/` instead of patching only the action named in the warning. After choosing a new action version, verify that the exact ref is actually published and resolvable on GitHub Actions; some projects publish immutable release tags without maintaining the corresponding moving major alias.

---

### 2026-04-22 — Website Had No `robots.txt` or `sitemap.xml` Metadata Routes

**Problem:** The docs site exposed indexable page metadata in `layout.tsx`, but it did not generate `robots.txt` or `sitemap.xml`, making crawler discovery weaker and leaving the canonical site URL duplicated in multiple places.

**Root cause:** The initial Next.js/Fumadocs website setup relied on page metadata only. The app-router metadata file conventions for `robots.ts` and `sitemap.ts` had not been wired in.

**Resolution:** Added `website/app/robots.ts` and `website/app/sitemap.ts`, backed by a shared `website/lib/site.ts` constant and the existing Fumadocs source loader so the sitemap includes the homepage plus docs routes. Updated `website/app/layout.tsx` to reuse the same site URL constant. Fix: uncommitted working tree

**Prevention:** For Next.js app-router sites, add metadata route files (`robots.ts`, `sitemap.ts`) alongside `layout.tsx` as part of the initial SEO surface, and keep the canonical site URL in a single shared constant so metadata and crawler outputs cannot drift.

---

### 2026-10-01 — mapbox-earcut 2.1 Broke Watertightness of Extruded 2D Meshes

**Problem:** After a dependency refresh, `test_extrude_2d_centered_hole` failed: `extrude_2d` on a field with a hole returned a non-watertight mesh (Euler number −18 instead of 0). Fresh PyPI installs were already affected because `mapbox-earcut>=1.0.1` resolves to 2.1.0.

**Root cause:** mapbox-earcut 2.1.0 skips collinear ring vertices when triangulating (63 of 80 vertices unused on the pixel-staircase contour; total cap area still correct). `_build_prism_mesh` built the side walls from every ring vertex, so walls met the caps in T-junctions. The code relied on earcut referencing every input vertex, which earcut never promised. Bisecting with `uv run --with <pkg>==<old>` isolated earcut; trimesh 5 and shapely were not involved.

**Resolution:** Walls are now built from the cap triangulation's boundary edges (edges used by exactly one cap triangle), so they match the caps under any earcut version; unreferenced vertices are dropped. Added a collinear-vertex regression test. Verified under both earcut 2.0.0 and 2.1.0. Fix: `43eaac1`

**Prevention:** When stitching meshes from a third-party triangulation, derive the shared boundary from the triangulation output, not from the input polygon. After `uv lock --upgrade`, bisect test failures one package at a time with `uv run --with pkg==old` before pinning anything.

---

### 2026-10-01 — isoext 0.6 Changed the GPU Dual Contouring API

**Problem:** `uv lock --upgrade` moved the `cuda` extra from isoext 0.5.1 to 1.0.0. The sdist failed to build locally, and the GPU DC call in `extract.py` would raise an uncaught `TypeError` on the new version.

**Root cause:** isoext 0.6.0 changed `dual_contouring(grid, its, level)` to `dual_contouring(grid, level, intersection=None, ...)`. Passing `its` positionally now collides with `level=`, raising a `TypeError` that the ImportError/RuntimeError fallback does not catch. isoext 0.6+ also requires CUDA ≥ 12.4 to build, and the WSL toolchain here has 12.0, so the new API cannot be verified locally (no GPU either).

**Resolution:** Capped the extra at `isoext>=0.5,<0.6` and added a TODO to port to the new API on a machine with a GPU. Fix: `27cce0c`

**Prevention:** isoext ships sdist-only and is never exercised by the test suite (no torch or GPU in CI), so its API drift is invisible to tests. Inspect its sdist (`src/isoext_ext.cu` bindings) before allowing a version bump.

**Related:** The universal `uv.lock` keeps numpy at 2.2.x and scipy at 1.15.x because gpytoolbox 0.3.7 (`mesh-quality` extra) caps them, while base installs from PyPI get the newest numpy and scipy. Test that combination separately in a scratch venv (`uv venv` + `uv pip install -e ".[vtk,hdf5,manifold]" pytest`). On 2026-10-01, numpy 2.5.3 + scipy 1.18.1 passed (284 passed, 2 skipped); the only deprecation warnings come from inside scikit-image 0.26.

---

### 2026-10-01 — fumadocs 16.15 Upgrade Broke the Website Type Check

**Problem:** After upgrading to fumadocs-core/ui 16.15 and fumadocs-mdx 15, `next build` failed type checking in `app/llms.txt/route.ts` and `mdx-components.tsx`.

**Root cause:** (1) `llms(source).index()` now returns `Promise<string>`. (2) fumadocs-ui 16.15 aliases MDX's `JSX.IntrinsicElements` to `React.JSX.IntrinsicElements`, which @react-three/fiber augments with every `THREE` export. Non-constructor exports (e.g. `createCanvasElement`) map to `never` props. An object spread of `MDXComponents` flattens the intersection, and those `Component<never>` members then fail the `NestedMDXComponents` index signature. Bisecting `@types/three`, `@types/mdx` and `@types/react` ruled each of them out.

**Resolution:** Awaited `llms().index()`. Merged MDX components with `Object.assign({}, defaults, { MeshViewer }, components)`, which keeps the intersection type and needs no cast. Removed the stale, tracked `website/package-lock.json`; `bun.lock` is now the only lockfile. Verified with `bun run types:check`, `bun run build`, and a headless Chromium check showing the MeshViewer canvases render with no console errors. Fix: `e7cbff8`

**Prevention:** Run `bun run types:check` after any fumadocs bump. In files that see react-three-fiber's JSX augmentation, avoid spreading `MDXComponents`-typed values.

---

### 2026-12-18 — Minimum versions for component removal and mesh quality

**Problem:** All six tests in `test_preprocess.py` failed with scikit-image 0.25.2. The VTK extras also allowed PyVista versions without `cell_quality()`.

**Root cause:** The manifest allowed older versions than the code supports. The lockfile hid both problems. The `max_size` parameter of `remove_small_objects()` requires scikit-image 0.26. PyVista added `cell_quality()` in 0.45.

**Resolution:** Set both minimum versions and update the installation guide. The 70 tests for preprocessing, extrusion, quality, plots, and VTK input passed with scikit-image 0.26.0 and PyVista 0.45.0. Fix: `262129c`

**Prevention:** When a call requires a new API, check the minimum version in each affected extra. Test the minimum versions separately from the lockfile.

---

### 2026-12-18 — NumPy index types in the dual isosurface grid

**Problem:** After the dependency update, `ty` reported a return type error in `Grid.ravel_nd()`.

**Root cause:** The annotation allowed only an array. NumPy returns an integer for one coordinate and an array for a batch of coordinates.

**Resolution:** The return type now includes `np.intp`. Both input shapes gave the expected indices. Fix: `05132a3`

**Prevention:** Check both scalar and batch inputs for functions that call NumPy overloads.

---

### 2026-12-18 — Website paths with TypeScript 7

**Problem:** TypeScript 7 rejected the website configuration with TS5102 and TS5090.

**Root cause:** TypeScript 7 removed `baseUrl`. The alias for the generated Fumadocs collection used `.source/*` without a relative path prefix.

**Resolution:** Remove `baseUrl` and use `./.source/*` for the collection. Fix: `1a0c89d`

**Prevention:** When the TypeScript version changes, run `bun run types:check` and `bun run build` in `website/`.
