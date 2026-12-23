# Precision Comparison Tool

## Pain Point Analysis

When the NPU and the CPU perform the same computation, the results may differ due to the data type, the computation order, and the hardware implementation. An exact equality check may incorrectly flag a normal floating-point rounding error as an error. Conversely, checking only a single maximum error cannot tell whether a small number of anomalies affect the overall result. Therefore, you need to compare both the error magnitude and the pass ratio.

## Tool Capability Overview

`precision_compare` is a precision comparison tool provided by DrivingSDK. It compares the NPU output with the CPU benchmark result point by point. The NPU output is the actual result to be verified, and the CPU benchmark result is the reference result. The tool uses them to calculate the absolute error, the relative error, and the overall pass rate.

The tool supports NumPy arrays, PyTorch tensors, lists, tuples, and numeric scalars, and you can use it for local debugging and automated testing. Before comparison, ensure that the two datasets contain the same number of elements and that elements at the same position have the same meaning.

## Contents Overview

[Quick Start](#quick-start) describes how to prepare data and complete the first comparison. [Pass/Fail Rules](#passfail-rules) explains how pass and failure are determined. [Parameter Configuration](#parameter-configuration) describes the default and explicit thresholds. [Result Handling](#result-handling) describes how to read the output and locate a failure. [Interface Reference](#interface-reference) lists the parameters and return fields together.

If you are using the tool for the first time, you are advised to read [Quick Start](#quick-start), [Pass/Fail Rules](#passfail-rules), [Parameter Configuration](#parameter-configuration), and [Result Handling](#result-handling) in that order. If you are already familiar with the comparison process, you can go directly to [Interface Reference](#interface-reference) to look up the parameters and return fields.

## Quick Start

For the first use, you are advised to keep the default thresholds and first confirm that the input and the comparison process are correct. The error is meaningful only when the elements of the two datasets correspond one to one in semantics and position. Therefore, before the call, prepare the NPU output and the CPU benchmark result, and confirm that they contain the same number of elements. The tool flattens the input before comparison.

Prepare the data as follows:

1. Prepare the NPU output and the CPU benchmark result.
2. Confirm that they contain the same number of elements.
3. Confirm that the same position after flattening represents the same service meaning.
4. If the original shapes must also be consistent, check the shapes yourself before the call.

After you prepare the data, run the first comparison with the default thresholds. The tool infers the default thresholds from the dtype of the first parameter `npu_pred` and prints the comparison details. For the default value of each data type, see [Parameter Configuration](#parameter-configuration).

Proceed as follows:

1. Call `precision_compare` to obtain the comparison result.
2. Read `passed` to determine whether the comparison passes.
3. Read `pass_rate` to learn the overall pass ratio.

```python
from mx_driving.tools.precision_compare import precision_compare

result = precision_compare(npu_pred, benchmark)
print(result.passed, result.pass_rate)
```

A `passed` value of `True` indicates that the current precision standard is met. When it is `False`, you can use the error indices and error fields to locate the problem further.

The tool provides a set of convenience interfaces that you can select according to the calling scenario.

| Interface | Return or Failure Behavior | Applicable Scenario |
| --- | --- | --- |
| precision_compare | Returns the complete `CompareResult` | Viewing statistics and error details |
| assert_precision | Returns `True` or `False` | Handling the comparison result on the caller side |
| check_precision | Returns `None` on pass and throws `AssertionError` on failure | Unit testing and CI |

For example, if you use `check_precision` in an automated test, you can terminate the test directly when the precision check fails:

```python
from mx_driving.tools.precision_compare import check_precision

check_precision(npu_pred, benchmark, verbose=False)
```

Note that `assert_precision` returns only a Boolean value and does not throw an exception automatically.

## Pass/Fail Rules

The tool first determines whether each data point passes, and then combines the overall pass rate and the maximum relative error to produce the final result. Understanding this process helps you interpret the result and set the thresholds correctly.

For floating-point data, a data point passes the single-point check when either of the following conditions is met:

- The absolute error is not greater than `abs_threshold`.
- The relative error is not greater than `err_threshold`.

For integer data, the NPU output must be exactly the same as the CPU benchmark result.

After the point-by-point check, the tool determines the overall result as follows:

1. Calculate the actual pass rate `pass_rate`.
2. Check whether the actual pass rate reaches `(1 - err_ratio) × 100%`.
3. For floating-point data, check the maximum relative error. If it reaches or exceeds `max_diff_hard`, the tool determines a failure directly.

Here, `err_threshold` controls the single-point error, and `err_ratio` controls the allowed proportion of failed data points. The two parameters have different meanings.

## Parameter Configuration

The default thresholds are suitable for quick verification. The default values are inferred from the dtype of the first parameter `npu_pred`:

| Data Type | `err_threshold` | `err_ratio` | Minimum Pass Rate |
| --- | --- | --- | --- |
| float16 | 1e-3 | 1e-3 | 99.9% |
| Other convertible floating-point types | 1e-4 | 1e-4 | 99.99% |
| Integer type | 0 | 0 | 100% |

If the project already has clear acceptance criteria, set the thresholds explicitly, including `err_threshold` and `err_ratio`. If you specify only `err_threshold` or only `err_ratio`, the other parameter still uses the default value for the dtype. When you need a custom standard, you are advised to set both parameters:

```python
result = precision_compare(
    npu_pred,
    benchmark,
    err_threshold=1e-3,
    err_ratio=1e-3,
)
```

This configuration allows at most 0.1% of the data points to fail and requires the remaining data points to meet the configured error condition.

When the benchmark result is close to zero, the relative error is easily amplified. In this case, you can set the absolute error threshold separately:

```python
result = precision_compare(
    npu_pred,
    benchmark,
    err_threshold=1e-4,
    err_ratio=1e-4,
    abs_threshold=1e-6,
)
```

This approach keeps the relative error constraint for ordinary values and also uses the absolute error to evaluate near-zero values. When `abs_threshold` is not set, it defaults to `err_threshold`.

## Result Handling

By default, the tool first outputs the point-by-point comparison data and then the thresholds, the pass rate, and the overall conclusion. The following example shows that all 3 data points meet the precision requirements, and the overall result is `Pass`:

```text
+=====================================================================+
| total_count:3;                                                      |
+---------------------------------------------------------------------+
|     Loop     ExpectOut       RealOut        FpDiff      RateDiff    |
|---------------------------------------------------------------------|
| 00000001     1.0000000     1.0000000     0.0000000     0.0000000   |
| 00000002     2.0000000     2.0005000     0.0005000     0.0002500   |
| 00000003     3.0000000     3.0001000     0.0001000     0.0000333   |
+---------------------------------------------------------------------+
|  DiffThd        PctThd        PctRlt    Result                      |
|---------------------------------------------------------------------|
|   0.0010         99.90%   100.000000%      Pass                     |
+=====================================================================+
```

The point-by-point fields in the example show the CPU benchmark result, the NPU output, and the error at each position. The summary fields determine whether the overall precision requirements are met. The fields are described as follows:

| Field | Description |
| --- | --- |
| DiffThd | Relative error threshold |
| PctThd | Required minimum pass rate |
| PctRlt | Actual pass rate |
| Result | Overall conclusion |
| ExpectOut | CPU benchmark result |
| RealOut | NPU output |
| FpDiff | Absolute error |
| RateDiff | Relative error |

When you read the output, first check `Result` for the overall conclusion, then compare `PctRlt` with `PctThd`, and finally use `Loop` and the point-by-point errors to locate the specific data.

### Precision Failure Output Example

When the precision check fails, do not relax the thresholds first. Instead, confirm that the inputs correspond to each other, and then determine the source of the deviation from the summary information and the error points. In addition to the point-by-point comparison table and the `Failed` summary row, the output also appends the maximum relative error and the error lines. For example, the following output contains 3 data points, and the third point fails:

```text
+=====================================================================+
| total_count:3;                                                      |
+---------------------------------------------------------------------+
|     Loop     ExpectOut       RealOut        FpDiff      RateDiff    |
|---------------------------------------------------------------------|
| 00000001     1.0000000     1.0000000     0.0000000     0.0000000   |
| 00000002     2.0000000     2.0005000     0.0005000     0.0002500   |
| 00000003     3.0000000     3.1000000     0.1000000     0.0322581   |
+---------------------------------------------------------------------+
|  DiffThd        PctThd        PctRlt    Result                      |
|---------------------------------------------------------------------|
|   0.0010         99.90%    66.666667%    Failed                     |
|---------------------------------------------------------------------|
| Maximum relative error is: 0.0322581.                              |
| Error Line                                                         |
|---------------------------------------------------------------------|
|     Loop     ExpectOut       RealOut        FpDiff      RateDiff    |
|---------------------------------------------------------------------|
| 00000003     3.0000000     3.1000000     0.1000000     0.0322581   |
+=====================================================================+
```

When you read a failure output, check `Result` first, then compare `PctRlt` with `PctThd`, and finally use `Error Line` to locate the data points that failed.

When the comparison fails, the tool outputs the error lines. You can also read the error information directly from the return value:

```python
result = precision_compare(npu_pred, benchmark, verbose=False)

if not result.passed:
    print(result.error_indices)
    print(result.error_benchmarks)
    print(result.error_predictions)
    print(result.error_rel_diffs)
```

`error_indices` contains zero-based flattened indices, which are suitable for locating the original data. In batch tests, set `verbose=False` to disable console details while keeping the complete return result.

When the precision check fails, you are advised to check the following in order:

1. Confirm that the element count, the original shape, and the element order of the inputs are consistent.
2. Check the data type and the thresholds that are actually used.
3. Check whether NaN, Inf, and the error indices are concentrated at specific positions.
4. Compare the maximum absolute error with the maximum relative error to identify the deviation characteristics.
5. Adjust the parameters according to the established precision standard. Do not relax the thresholds only to pass the test.

### NaN or Inf Output Example

When either input contains NaN or Inf, the tool outputs a warning before the point-by-point data and counts special values in the NPU output and the CPU benchmark result separately:

```text
+=====================================================================+
| total_count:4;                                                      |
+---------------------------------------------------------------------+
| Warning: npu_pred contains 1 NaN, 2 Inf; benchmark contains 0 NaN, 1 Inf. |
+---------------------------------------------------------------------+
|     Loop     ExpectOut       RealOut        FpDiff      RateDiff    |
|---------------------------------------------------------------------|
| ...                                                                 |
```

The warning indicates that special values exist in the input, which does not mean that the overall result must fail. NaN and Inf are handled by separate rules. NaN at the same position and Inf with the same sign are considered a pass, and other mismatches are considered a failure. If special values are not allowed in the service, additionally check whether the NaN and Inf counts in the return value are zero.

## Interface Reference

This section lists the parameters and return fields for easy reference in daily work.

### Parameters

```python
precision_compare(
    npu_pred,
    benchmark,
    err_threshold=None,
    err_ratio=None,
    *,
    abs_threshold=None,
    max_diff_hard=0.1,
    display_lines=30,
    verbose=True,
)
```

| Parameter | Required | Data Type | Description |
| --- | --- | --- | --- |
| npu_pred | Yes | NumPy array, PyTorch tensor, list, tuple, or numeric scalar | NPU output |
| benchmark | Yes | NumPy array, PyTorch tensor, list, tuple, or numeric scalar | CPU benchmark result |
| err_threshold | No | float or int | Relative error threshold. If omitted, it is inferred from the dtype of `npu_pred` |
| err_ratio | No | float or int | Allowed proportion of failed data points, in the range [0, 1] |
| abs_threshold | No | float or int | Absolute error threshold. It defaults to `err_threshold` |
| max_diff_hard | No | float or int | Hard threshold for the maximum relative error. The default is 0.1 |
| display_lines | No | int | Maximum number of displayed detail lines. The default is 30, and the minimum is 2 |
| verbose | No | bool | Whether to print details. The default is `True` |

The tool flattens the input before comparison. Therefore, only the element count must match. To avoid misaligned comparison, you are advised to also check the original shapes before the call. For a PyTorch tensor, the tool detaches it from the computation graph, moves it to the CPU, and converts it to a NumPy array.

### Return Values

`precision_compare` returns a `CompareResult` named tuple.

| Field | Data Type | Description |
| --- | --- | --- |
| passed | bool | Whether the comparison passes |
| pass_rate | float | Actual pass rate, in the range 0 to 100.0 |
| max_abs_err | float | Maximum absolute error |
| max_rel_err | float | Maximum relative error |
| mean_abs_err | float | Mean absolute error |
| mean_rel_err | float | Mean relative error |
| error_indices | ndarray | Flattened indices of the failed points |
| error_benchmarks | ndarray | CPU benchmark results of the failed points |
| error_predictions | ndarray | NPU outputs of the failed points |
| error_abs_diffs | ndarray | Absolute errors of the failed points |
| error_rel_diffs | ndarray | Relative errors of the failed points |
| nan_count_pred | int | Number of NaN values in the NPU output |
| nan_count_bench | int | Number of NaN values in the CPU benchmark result |
| inf_count_pred | int | Number of Inf values in the NPU output |
| inf_count_bench | int | Number of Inf values in the CPU benchmark result |
| total_count | int | Total number of data points |
