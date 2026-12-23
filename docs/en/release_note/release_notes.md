# Release Notes

## Key Features

Driving SDK is an operator and model acceleration library based on the Ascend NPU platform for autonomous driving scenarios, vision-language-action (VLA) for embodied AI, and world models. It adds adaptation for autonomous driving models such as DiffusionDriveV2 and DinoV3, and for VLA and world models such as Cosmos3-nano, FastWAM, and GR00T-N1.7.

## Version Mapping

### Product Version

<table><tbody><tr><th class="firstcol" valign="top" width="26.25%"><p>Product</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p><span>Driving SDK</span></p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>Version</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers=><p>26.2.0</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>Version Type</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p>Release version</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>Release Date</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p>October 2026</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>Maintenance</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p>6 months</p>
</td>
</tr>
</tbody>
</table>

> [!NOTE]
> For information about Driving SDK version maintenance, see the [Branch Maintenance Policy](../../../README_en.md#driving-sdk-branch-maintenance-strategy).

### Related Product Versions

**Table 1**  Driving SDK software version compatibility table

|Driving SDK Branch|CANN Version|TorchNPU Version|Python Version|PyTorch Version|
|--|--|--|--|--|
|master (version under development)|Under development|Under development|3.9, 3.10, 3.11|2.7.1|
|branch_v26.2.0|9.2.0|26.2.0|3.9, 3.10, 3.11|2.7.1|
|branch_v26.1.0|9.1.0|26.1.0|3.9, 3.10, 3.11|2.7.1|
|branch_v26.0.0|9.0.0|26.0.0|3.9, 3.10, 3.11|2.7.1|

> [!NOTE]
> You can choose a Driving SDK code branch as needed, then download the source code and install it.

## Version Compatibility

> [!NOTE]
>
> In the tables in this section, "/" indicates that the versions cannot be used together, and "Y" indicates that they can.

**Table 2**  Driving SDK and TorchNPU version compatibility

<table style="table-layout: fixed; width: 750px">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th rowspan="2">Driving SDK</th>
      <th colspan="5">TorchNPU Version</th>
    </tr>
    <tr>
      <th>7.2.0</th>
      <th>7.3.0</th>
      <th>26.0.X</th>
      <th>26.1.X</th>
      <th>26.2.X</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.0.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.1.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.2.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

**Table 3**  Driving SDK and CANN version compatibility

<table style="table-layout: fixed; width: 750px">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th rowspan="2">Driving SDK</th>
      <th colspan="5">CANN Version</th>
    </tr>
    <tr>
      <th>8.3.RCX</th>
      <th>8.5.0</th>
      <th>9.0.X</th>
      <th>9.1.X</th>
      <th>9.2.X</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.0.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.1.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.2.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

## Important Notes

None

## Update Notes

### New Features

- PointTransformerV3 model performance improves by 30%.
- Added adaptation for the DinoV3 model.
- Added adaptation for the DiffusionDriveV2 model.
- Added adaptation for the FastWAM model.
- Added adaptation for the GR00T-N1.7 model.
- Added adaptation for the Cosmos3-nano model.
- The `cartesian_to_frenet` API supports <term>Ascend 950PR&950DT products</term>.

### Deleted Features

None

### Interface Change Notes

None

### Resolved Issues

None

### Known Issues

None

## Upgrade Impact

### Impact on the System During the Upgrade

- Impact on services:

    The software version upgrade interrupts services.

- Impact on network communication:

    There is no impact on network communication.

### Impact on the System After the Upgrade

None

## Documentation

|Document|Description|Update Notes|
|--|--|--|
|[Software Installation](../installation/installation.md)|Guides you through installing Driving SDK on the NPU, covering hardware and OS compatibility, software version compatibility, driver and firmware installation, and three installation methods: image installation, online installation, and source code installation. It helps you quickly set up the Driving SDK development environment.|-|
|[Quick Start](../get_started/quick_start_guide.md)|Uses the `scatter_max` operator and the BEVFusion model as examples to guide developers who are new to Driving SDK through high-performance operator invocation and model training tasks on the NPU, helping them quickly get started with distributed training of autonomous driving models.|-|
|[Model Optimization](../migration_tuning/model_optimization.md)|Guides you through performance optimization of autonomous driving models that have been migrated to the Ascend NPU, covering guidance on optimization methods and an end-to-end optimization example.|-|
|[One-Click Patcher (Quick Start)](../features/patcher.md)|Introduces what One-Click Patcher is, why you need it, and how to get a model running as quickly as possible.|-|
|[One-Click Patcher (Feature Details)](../features/patcher_features.md)|Describes in detail the underlying logic, implementation principles, and specific interfaces of each One-Click Patcher feature.|-|
|[Precision Comparison Tool](../tools/precision_compare.md)|Uses the `precision_compare` precision comparison tool to compare NPU output with CPU benchmark results point by point.|-|
|[Performance Comparison Tool](../tools/ops_perf.md)|Uses the `ops_performance` performance comparison tool to collect the performance of operators or code processes, and compare performance changes before and after optimization or across different historical versions.|-|

## Virus Scan Results

| Antivirus Software | Antivirus Software Version | Virus Database Version | Scan Time | Scan Result |
|---|---|---|---|---|
| QiAnXin | 8.0.5.5260 | 2026-09-27 08:00:00.0 | 2026-09-28 | No viruses or malware |
| Kaspersky | 12.0.0.6672 | 2026-09-28 10:09:00 | 2026-09-28 | No viruses or malware |
| Bitdefender | 7.5.1.200224 | 7.101487 | 2026-09-28 | No viruses or malware |

## Fixed Vulnerabilities

None

## Revision History

| Document Version | Release Date | Change Description |
| --- | --- | --- |
| 01 | 2026-10-15 | First official release. |
