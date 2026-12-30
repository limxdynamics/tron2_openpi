# Changelog

This file records user-visible and repository-governance changes.

## Unreleased

### Added

- Added the `tron2-beans` TRON2 Bean Pouring dataset to the public task
data list: 1,393 teleoperated demonstrations with BrainCo dexterous hands
(615,383 frames, 5.7 hours at 30 fps; LeRobot v2.1, CC BY 4.0; 18.7 GB).
Dataset: https://huggingface.co/datasets/limxdynamics/tron2-beans. Both
READMEs now link all seven public TRON2 task datasets.

## [1.0.0] — 2026-12-03

First tagged release. It covers everything published since the repository went
public in July 2026.

### Added

- README links to the public TRON2 task datasets on Hugging Face, one
  repository per task (`limxdynamics/tron2-candy`, `tron2-clothes`,
  `tron2-desktop-clean`, `tron2-sort-fruits`, `tron2-banana`,
  `tron2-chassis`; LeRobot v2.1, CC BY 4.0), with a badge and a download
  example in the training section.
- README demo: real-robot footage of TRON2 folding a T-shirt (Cloth task) and
  handing candy to empty hands (Candy task), as 2× GIFs and MP4s under
  `docs/media/`.
- GitHub issue forms and a pull request template for public contributions.
- Software-only CPU continuous integration checks for repository readiness and
  the `openpi-client` image and msgpack utilities.
- Private security reporting guidance using the approved repository contact.
- Network deployment boundary documentation for the controlled robot LAN and
  current transport limitations.
- Reproducible external example dependencies for ALOHA and LIBERO, with pinned
  source checkouts that are not bundled in the repository snapshot.
- License and provenance documentation for the OpenPI working baseline,
  inherited components, local modifications, and Gemma model-asset boundary.
- English and Chinese user guides for the public Cloth task.
- YAML task configuration support for selecting the number of FSDP devices.
- ModelScope as an additional public mirror for TRON2 OpenPI model weights.
- Modular TRON2 training and deployment for ServoJ/ServoP arms,
  gripper/BrainCo2 paired hands, head, chassis, and lifter layouts from 16D to
  31D.
- State/action dimension negotiation between task configs, policy serving, and
  deployment clients.
- `--physical-dim` support in the portable one-command training entrypoint.
- Public deployment profiles for the 26D ServoP/BrainCo2 layout and the 21D
  ServoJ/gripper/head/chassis/lifter layout.

### Changed

- Standardized the English and Chinese README language navigation.
- Normalized public TRON2 task config names to start their task suffix with a
  lowercase letter.
- Made RTC action postprocessing and recording layout-aware, including safe
  handling for ServoP quaternion actions and BrainCo2 hand slices.
- Updated the BrainCo and chassis server profiles with their deployment
  checkpoint paths.
- Both READMEs name the deploy profile pair for every public task, list all six
  in the deployment section instead of only Candy, and mark which profiles use
  hardware-based names.
- Formatted the tree with the repository's own `ruff` configuration and cleared the
  findings it reported, so the `pre-commit` workflow passes. No runtime behavior
  change; `warmup_policy()` and the two RTC client entry points now take their
  boolean flag as a keyword argument, and four imports that follow the sibling
  `tron2_env` path setup carry `# noqa: E402`.

### Fixed

- Stabilized quantile normalization for nearly constant state and action
  dimensions to prevent amplified training targets and gradient spikes.
- ModelScope links in both READMEs and in the model badge pointed at the retired
  `limx-tron2` namespace, which returns 404; they now use `limxdynamics`.
- `policy.repo_id` is documented as the asset directory that has to exist inside
  the downloaded checkpoint, and the config table is marked as the in-code
  defaults rather than the published layout.
- `INSTALL.md` and `INSTALL_CN.md` cloned from the retired `limx-tron2`
  organisation; both now point at `limxdynamics`, matching the repository's own
  URLs.
