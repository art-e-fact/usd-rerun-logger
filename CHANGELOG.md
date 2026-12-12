# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-23

### Added
- Record the appearance, removal and recreation of USD geometry with `UsdRerunLogger(stage, static_geometry=False)`.

### Changed
- Compact mesh subset payloads by omitting unreferenced vertices.
- Install only the Gymnasium dependencies used by the Rerun wrapper.
- Drop the moviepy dependency: `LogRerun`'s default episode trigger no longer imports `gymnasium.utils.save_video`. Install moviepy yourself if your code relied on it being pulled in, for example for Gymnasium's `RecordVideo`.

### Fixed
- Fix cubes ignoring their bound material's solid color. A `UsdPreviewSurface` that authors no diffuse color now gets that shader's default, 0.18 grey.
- Fix `log_stage()` failing on, or logging broken geometry for, a mesh with invalid topology such as an out-of-range face vertex index. Such a mesh is now skipped with a warning.
- Fix `import usd_rerun_logger` raising `TypeError` with gymnasium>=1.3.0, where `RenderFrame` is no longer a `TypeVar`
- Fix `log_stage()` failing on a mesh without faces or without points. The first is now logged as a point cloud, the second is skipped with a warning.

### Removed
- Remove the unused `log_mesh` and `log_cube` helpers. `log_visuals` logs both.

## [0.5.0] - 2026-03-12

### Added
- Implement loading textrure maps from URLs: https://github.com/art-e-fact/usd-rerun-logger/pull/19

### Changed
- Relax gymnasium dependency to avoid conflict with isaaclab==2.3.2.post1

## [0.4.0] - 2026-01-15

### Changed

 - Log both, step and timestamp based timelines in the Gymnasium wrapper https://github.com/art-e-fact/usd-rerun-logger/pull/14
 - Fix inconsistent save_path argument in the loggers https://github.com/art-e-fact/usd-rerun-logger/pull/15
 - Rework readme, examples and improve project automation https://github.com/art-e-fact/usd-rerun-logger/pull/16

## [0.3.0] - 2026-01-04

### Changed

 - Implement Gymnasium wrapper https://github.com/art-e-fact/usd-rerun-logger/pull/12
 - Set up generated documentation https://github.com/art-e-fact/usd-rerun-logger/pull/13 

## [0.2.0] - 2025-12-29

### Changed

- Code Cleanup

### Added

- Examples added to repository
- License File

## [0.1.0] - 2025-12-25

### Added

- Beginning of semantic versioning.
