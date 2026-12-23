# Performance Comparison Tool

## Pain Point Analysis

NPU operator optimization requires stable performance data as a basis. Timing directly before and after a function call may produce inaccurate results due to factors such as asynchronous NPU execution, first-time initialization, and host scheduling. If the collection scope or timing basis differs before and after optimization, the data cannot be compared directly. Therefore, you need a unified warmup, synchronization, sampling, and comparison process.

## Tool Capability Overview

`ops_performance` is a performance comparison tool provided by DrivingSDK. It collects the performance of an operator or code process and compares performance changes before and after optimization or across different historical versions. The tool supports the following tasks:

- Save the device duration or host end-to-end duration of the current operator.
- Compare an operator or code process before and after optimization.
- Compare the current result with one or more historical CSV files.
- Generate a performance verdict based on the regression threshold.

The tool only collects and compares performance. It does not check output precision, and it does not automatically prepare inputs or restore the run state of each round. After a call completes, the tool returns the result of the last formal execution of the function under test. Therefore, the original test can continue to verify the output.

## Contents Overview

| Section | Description |
| --- | --- |
| [Performance Comparison Process](#performance-comparison-process) | Describes the Baseline and Performance working modes, the performance comparison steps, and quick usage |
| [Performance Test Preparation](#performance-test-preparation) | Describes the scope under test, the timer, the number of samples, and the configuration method |
| [Baseline Performance Collection (Baseline Mode)](#baseline-performance-collection-baseline-mode) | Describes how to collect and save the baseline performance before optimization |
| [Optimization Result Comparison (Performance Mode)](#optimization-result-comparison-performance-mode) | Describes how to collect the performance after optimization and compare it with the Baseline result |
| [Performance Comparison Report](#performance-comparison-report) | Describes the CSV fields and the performance verdict |
| [FAQ](#faq) | Describes troubleshooting for the collection scope and exceptions |
| [Interface Parameters](#interface-parameters) | Lists the call interface and configuration parameters |
| [Precautions](#precautions) | Describes the usage boundaries of the tool |

If you are using the tool for the first time, you are advised to read [Performance Comparison Process](#performance-comparison-process), [Performance Test Preparation](#performance-test-preparation), [Baseline Performance Collection (Baseline Mode)](#baseline-performance-collection-baseline-mode), [Optimization Result Comparison (Performance Mode)](#optimization-result-comparison-performance-mode), and [Performance Comparison Report](#performance-comparison-report) in the following order. If you have already collected a baseline, you can go directly to [Optimization Result Comparison (Performance Mode)](#optimization-result-comparison-performance-mode).

## Performance Comparison Process

The performance comparison tool provides two working modes. The `baseline` mode saves the baseline performance before optimization, and the `performance` mode collects the performance after optimization and generates the comparison result. Understanding the purpose of the two modes first helps you clarify whether each collection generates baseline data or a comparison report.

Whether performance is fast or slow is a relative conclusion. The performance comparison tool first establishes a baseline and then collects the optimized operator performance using the same basis. The comparison result is meaningful only when both collections use the same input, scope under test, timing metric, and sampling conditions.

A complete performance comparison contains the following steps:

1. Determine the scope under test and prepare in advance the inputs and environment that should not be counted in the duration.
2. Select a timing metric and ensure that the collections before and after optimization use the same `timer`.
3. Use `baseline` mode to run the operator before optimization and generate a baseline CSV.
4. Use `performance` mode to run the optimized operator under the same conditions.
5. Read the Performance CSV and determine the performance improvement or regression.

The following figure shows the relationships among the data files. The implementation before operator optimization is collected in `baseline` mode to generate a Baseline CSV. The optimized implementation collects the performance in `performance` mode and reads that CSV file for performance comparison, and finally generates a Performance CSV. In the figure, Baseline indicates the baseline data before optimization, and Candidate indicates the data to be compared after optimization.

```text
Pre-optimization implementation → Collect Baseline performance in baseline mode → Generate Baseline CSV
                                                    ↓
Post-optimization implementation → Collect Candidate performance in performance mode → Generate Performance CSV → View performance changes
```

### Quick Start

The most common usage is to first save the Baseline result before optimization and then read that result to compare the optimized operator. You must use the same `case_id` before and after optimization.

1. Use baseline mode to collect the operator before optimization and generate a Baseline CSV.

    ```python
    from mx_driving.tools.ops_perf import ops_performance

    ops_performance(
        original_op,
        x_npu,
        _perf={
            "mode": "baseline",
            "case_id": "my_op_fp16",
        },
    )
    ```

2. Use performance mode to collect the optimized operator, and pass the Baseline CSV path generated in the preceding step through `baseline_files`.

    ```python
    output = ops_performance(
        optimized_op,
        x_npu,
        _perf={
            "mode": "performance",
            "case_id": "my_op_fp16",
            "baseline_files": ["path/to/baseline.csv"],
        },
    )
    ```

Replace `path/to/baseline.csv` with the path of the file generated in the first step. After the run, a Performance CSV is generated, which you can use to view the duration changes before and after optimization. If you need to adjust the timing and sampling conditions, continue reading [Performance Test Preparation](#performance-test-preparation).

## Performance Test Preparation

To complete the performance comparison process, you first need to prepare the performance test. Performance comparison targets the optimized operator (referred to as Candidate in this document) and the operator before optimization (referred to as Baseline in this document). Candidate and Baseline are comparable only when the scope under test, timing metric, and sampling conditions are the same. Therefore, before you modify the original call, confirm in turn which code segment to measure, which type of duration to focus on, and how many samples to execute. Then write these conditions into the call through `_perf`. When multiple test cases use the same conditions, you can further use `set_perf` to reuse the configuration.

### Scope Under Test

The scope under test determines which operations are counted in the performance data. Common scopes include a single-operator test, a combined process test consisting of multiple operators, and an end-to-end test that contains forward and backward computation. Among these, a single-operator test usually collects only the duration of the operator itself. Therefore, you should complete input preparation and initialization outside `ops_performance`. A combined process test or an end-to-end test requires you to encapsulate the complete process that you want to collect into the function under test.

When you determine the scope, go through the following steps:

1. Clarify whether the target is a single operator, a combined process, or a forward and backward process.
2. Encapsulate the code that needs to be measured repeatedly into a callable. A callable is an object that Python can call directly, such as a function, a method, or a class instance that implements `__call__`. For the specific encapsulation code, see the forward and backward example in [Baseline Performance Collection (Baseline Mode)](#baseline-performance-collection-baseline-mode).
3. Move input transfer and initialization that are not part of the scope under test out of the call.
4. Ensure that each round of execution uses equivalent inputs and run state.

Only after you clarify the scope can you select the timing metric that matches the optimization goal.

### Timing Metrics

`timer` is the timing mode of the performance comparison tool. It specifies which duration to measure during formal sampling. Kernel execution time and interface end-to-end time reflect different problems. An incorrect choice of `timer` may make the collected data correct while the performance conclusion is invalid. `timer` does not have a one-to-one correspondence with the scope under test. A single-operator test, a combined process test, and an end-to-end test can all choose `device`, `host`, or `both`. The difference lies in whether the device-side kernel duration or the host end-to-end duration is measured.

| `timer` | Measurement Scope | Collection Method | Recommended Scenario |
| --- | --- | --- | --- |
| device | Sum of the NPU kernel durations generated by each call | NPU-only Level0 profiler | Analyze kernel or operator device-side performance |
| host | From the start of the Python call to the completion of NPU synchronization | Synchronization with `perf_counter_ns` | Analyze the end-to-end latency of a single interface |
| both | Collect the two preceding durations separately | Complete device sampling first, then perform host sampling | Observe device-side and end-to-end metrics at the same time |

`device` does not include host dispatch or the idle time between kernels. `host` includes the Python call, task dispatch, NPU execution, and synchronization wait.

Follow these principles when you choose:

- When you optimize a kernel implementation, prefer `device`.
- When you optimize a Python call, task dispatch, or single-interface latency, use `host`.
- When you cannot determine the bottleneck location or need to observe both metrics at the same time, use `both`.
- Baseline and Candidate must always use the same `timer`.

`timer="both"` performs two independent groups of formal sampling instead of timing both in a single call. This approach avoids profiler interference with the host result, but increases the number of executions.

### Number of Samples

The first run of the performance collection process may include initialization and cache establishment, in which case the collected performance is inaccurate. Therefore, you need to perform warmup first. The number of formal samples, `repeat`, reduces the impact of occasional jitter. The default values are `warmup=5` and `repeat=5`, which you can usually use directly.

The number of calls to the function under test is as follows:

| Timing Method | Number of Calls |
| --- | --- |
| `device` or `host` | warmup + repeat |
| `both` | warmup + 2 × repeat |

For operators with a short duration or large fluctuation, you can appropriately increase `repeat`. For functions that modify inputs or accumulate gradients, ensure a consistent state in each round first. After you determine the timing mode and the number of samples, pass these configurations into a single performance collection through `_perf`.

### Per-Call Configuration

`_perf` is the per-call configuration of `ops_performance`, used to control the working mode, timing mode, and sample count of the current test case. For a single test case, prefer this configuration method, because it lets you confirm the sampling conditions directly from the call site. In the following example, `my_op` indicates the function under test and `x_npu` indicates the prepared input. The example uses `baseline` mode to collect the device duration and performs 10 formal samples after 5 warmup calls:

```python
from mx_driving.tools.ops_perf import ops_performance

output = ops_performance(
    my_op,
    x_npu,
    _perf={
        "case_id": "my_op_fp16",
        "mode": "baseline",
        "timer": "device",
        "warmup": 5,
        "repeat": 10,
    },
)
```

The configuration in the example has the following meanings:

| Configuration | Purpose | Example Effect |
| --- | --- | --- |
| case_id | Identifies the current test case | The CSV uses `my_op_fp16` to identify this row of data |
| mode | Specifies the working mode | `baseline` means saving the current baseline performance |
| timer | Specifies the timing mode | `device` means collecting the sum of NPU kernel durations |
| warmup | Specifies the number of warmup calls | The first 5 calls are not included in the statistics |
| repeat | Specifies the number of formal samples | The last 10 calls are used to calculate the average duration |

These parameters affect only the current `ops_performance` call, and the other parameters keep their default values. After you complete the configuration, the call returns the result of the last formal execution of `my_op` and writes the average duration to the Baseline CSV. For the complete adaptation method of a real operator, see [Baseline Performance Collection (Baseline Mode)](#baseline-performance-collection-baseline-mode). When the same script contains multiple test cases with the same configuration, use shared configuration to reduce duplicate code.

### Shared Configuration

When the same script contains multiple performance test cases, you can use `set_perf` to extract the repeated `mode`, `timer`, `warmup`, and `repeat` configurations. Unlike `_perf`, which affects only a single call, the configuration set by `set_perf` serves as the default value for subsequent calls in the current process.

The relationship between the two configuration methods is as follows:

| Configuration Method | Effective Scope | Applicable Scenario | Priority |
| --- | --- | --- | --- |
| _perf | The current call | A single test case or a test-case-specific configuration | High |
| set_perf | Subsequent calls in the current process | Multiple test cases that reuse the same configuration | Low |

The following example changes the per-call configuration in the preceding section into a shared configuration. The two test cases reuse the same sampling conditions and set only different `case_id` values in their respective `_perf`:

```python
from mx_driving.tools.ops_perf import ops_performance, set_perf

set_perf(
    mode="baseline",
    timer="device",
    warmup=5,
    repeat=10,
)

ops_performance(op_a, x_npu, _perf={"case_id": "case_a"})
ops_performance(op_b, y_npu, _perf={"case_id": "case_b"})

set_perf()
```

In the end, both test cases use `baseline` mode, device timing, 5 warmup calls, and 10 formal samples. A configuration with the same name in a single `_perf` has higher priority. For example, `_perf={"case_id": "case_b", "repeat": 20}` makes `case_b` perform 20 formal samples on its own. The example calls `set_perf()` at the end to clear the shared configuration, so that these settings do not continue to affect other test groups in the same process.

The two preceding sections explain how to pass sampling conditions to the tool. The configuration method does not change the order of performance comparison. When you use the tool for the first time, you should still complete Baseline collection first.

## Baseline Performance Collection (Baseline Mode)

Baseline is the reference value for performance comparison. When you use the tool for the first time, collect the performance before optimization first. This approach both confirms that the test environment and the function under test work properly and generates the baseline file required for later comparison. This section sets only the required test case identifier to show the minimal adaptation method. If you need to adjust the sampling conditions, you can add `_perf` as described in [Per-Call Configuration](#per-call-configuration).

Assume that the original code calls the operator directly:

```python
src_npu = src.npu()
index_npu = index.npu()

output = mx_driving.scatter_add(src_npu, index_npu, dim=0)
```

During adaptation, keep the original function and parameters and add only an outer `ops_performance` call. Complete input preparation before the call and collect only the operator duration, so that non-operator overhead does not affect the collected result.

Collect the Baseline by following these steps:

1. Import `ops_performance`.
2. Pass the original function as the first parameter.
3. Pass the original positional and keyword arguments in order.
4. Set a `case_id` in `_perf` that can distinguish the test scenario.
5. Run the script and view the generated Baseline CSV.

The following code is an example of collection. The default value of `mode` is `baseline`. Therefore, the code can omit this configuration:

```python
from mx_driving.tools.ops_perf import ops_performance

src_npu = src.npu()
index_npu = index.npu()

output = ops_performance(
    mx_driving.scatter_add,
    src_npu,
    index_npu,
    dim=0,
    _perf={"case_id": "scatter_add_fp16"},
)
```

The default configuration performs 5 warmup calls and 5 formal device samples and writes the average duration to the CSV. `output` is the result of the last formal call. Therefore, subsequent precision checks require no changes. After you complete this section, you obtain a Baseline CSV, which you can then use to compare the optimized implementation.

If the logic you need to collect spans multiple lines, encapsulate the complete process into a callable first, to ensure that the tool repeatedly executes the same test unit. The following example uses a forward and backward process. Before each round, it calls `model.zero_grad(set_to_none=True)` to clear gradients, which prevents gradient accumulation from affecting the duration and memory:

```python
def forward_backward(model, x):
    model.zero_grad(set_to_none=True)
    output = model(x)
    output.sum().backward()
    return output

output = ops_performance(
    forward_backward,
    model,
    x_npu,
    _perf={"case_id": "model_forward_backward"},
)
```

This example includes gradient clearing in the process under test. If you do not want to measure the duration of gradient clearing, use another state restoration method in the function under test, but you must ensure that Baseline and Candidate use the same method and that the gradient state before each round is consistent.

## Optimization Result Comparison (Performance Mode)

After you obtain the Baseline, use performance mode to collect the performance of the optimized Candidate. Performance mode contains two configurations: read a saved historical baseline and compare it with the current Candidate, or collect the Baseline and Candidate in sequence in the same script and compare them directly. The former suits cross-version regression and CI, and the latter suits local comparison of two operator implementations before and after optimization.

| Comparison Condition | Recommended Method | Required Configuration | Output Effect |
| --- | --- | --- | --- |
| A stable Baseline CSV already exists | Historical baseline comparison | `mode="performance"` and `baseline_files` | Suits cross-version regression and CI |
| No baseline file exists, and you only need to compare two implementations quickly | Direct comparison in the same script | `mode="performance"`, `flag`, and the same `case_id` | Suits local optimization verification |

### Historical Baseline Comparison

Historical file comparison suits continuous integration and cross-version regression testing. It uses a saved Baseline CSV, which lets the current Candidate compare with a fixed baseline.

Perform the historical comparison by following these steps:

1. Use baseline mode to save the result before optimization.
2. Ensure that Candidate uses the same input, shape, dtype, and run environment.
3. Pass one or more baseline CSV paths through `baseline_files`.
4. Set `details=True` to view the regression ratio and the verdict.
5. Run Candidate and view the Performance CSV.

In the following example, `baseline_csv` is the CSV path generated by [Baseline Performance Collection (Baseline Mode)](#baseline-performance-collection-baseline-mode). The tool reads this file, collects `optimized_op`, and generates a detailed report using a 5% regression threshold:

```python
output = ops_performance(
    optimized_op,
    x_npu,
    _perf={
        "mode": "performance",
        "case_id": "my_op_fp16",
        "baseline_files": [baseline_csv],
        "threshold_pct": 5.0,
        "details": True,
    },
)
```

The tool looks up historical records by `Case ID` and the occurrence order of that case. When a parameterized test uses the same `case_id` multiple times, the Nth call matches the Nth record with the same name in the baseline. When multiple baseline files have a match, each file generates one row of comparison results.

### Same-Script Performance Comparison

When no Baseline CSV exists, you can quickly compare two implementations in the same process. The two calls must use the same `case_id` and `timer` and set the `baseline` and `candidate` flags respectively. The following example registers the pre-optimization implementation `old_op` first and then the post-optimization implementation `new_op`. After the second call completes, the tool pairs the data on both sides and generates a detailed report:

```python
ops_performance(
    old_op,
    x_npu,
    _perf={
        "mode": "performance",
        "flag": "baseline",
        "case_id": "my_op_fp16",
    },
)

ops_performance(
    new_op,
    x_npu,
    _perf={
        "mode": "performance",
        "flag": "candidate",
        "case_id": "my_op_fp16",
        "details": True,
    },
)
```

The tool pairs records by call script, `case_id`, `timer`, and rank, and the execution order does not matter. The report is written only after both sides complete. If one side is still missing when the process exits, the report records `INCOMPLETE_PAIR`.

## Performance Comparison Report

After sampling completes, the performance comparison tool writes the results to a CSV. Locate the report first and then check the duration and verdict fields, which lets you quickly confirm whether Candidate is better than Baseline.

### Output Files

When `output_dir` is not specified, the report is saved next to the call script by default:

```text
{call script directory}/performance_data/{call script name}/
```

For example, the default directory of `tests/torch/test_scatter_add.py` is:

```text
tests/torch/performance_data/test_scatter_add/
```

The file name contains the script name, mode, and timestamp:

```text
{script name}_{baseline|performance}_{timestamp}[_rankN][_timer][_details].csv
```

The timer suffix applies only to Performance files, and the details suffix appears when detailed output is enabled.

In the same process, results with identical values for the following information are appended to the same CSV, with one row per case:

- Call script
- Output directory
- Working mode
- Rank
- Whether details is enabled
- The timer used in performance mode

Therefore, a test script usually generates only a small number of reports rather than creating a separate file for each `case_id`.

### Baseline Result

The Baseline report saves the current performance, which you can use to establish a historical baseline or analyze the duration separately. The header always contains the following fields:

| Field | Description |
| --- | --- |
| Case ID | Identifier of the test case |
| Device Time (us) | Average duration of formal device samples |
| Host + Device Time (us) | Average end-to-end duration of formal host samples |

Unselected timing columns are left empty. For example, a report with default device timing looks like this:

```csv
Case ID,Device Time (us),Host + Device Time (us)
scatter_add_fp16,12.480,
```

After you set `details=True`, the output additionally includes `Meta`, which contains the device, version, Git commit, sampling configuration, statistics, and the `metadata` that you provide. This information helps you confirm whether different reports are comparable.

### Performance Result

The Performance report records the Baseline, Candidate, and performance change. The performance change is calculated with the following formulas:

```text
Performance Comparison = (Baseline / Candidate - 1) × 100%
Regression = max(0, (Candidate / Baseline - 1) × 100%)
```

A positive Performance Comparison indicates that Candidate is faster, and a negative value indicates that Candidate regressed. The two metrics use different formulas. Therefore, the speedup percentage and the regression percentage are not directly interchangeable.

A basic report for a device comparison looks like this:

```csv
Case ID,Baseline Device Time (us),Candidate Device Time (us),Device Performance Comparison
scatter_add_fp16,12.480,10.000,+24.80%
```

After you set `details=True`, the report additionally includes Regression, Verdict, Baseline File, and Meta. The verdict rules are as follows:

| Status | Meaning |
| --- | --- |
| PASS | The regression ratio is less than or equal to `threshold_pct` |
| REGRESSION | The regression ratio is greater than `threshold_pct` |
| MISSING_BASELINE | No matching record is found in the historical file |
| INCOMPLETE_PAIR | The in-process comparison is missing one side |

The default is `threshold_pct=5.0`. The verdict is written only to the detailed report, and performance regression does not automatically raise an exception. If CI needs to fail because of the regression, the upper-layer process should read the report and run an assertion.

## FAQ

This section addresses two common problems: the collection result contains unexpected non-operator overhead, and the collection process raises an exception or the report records an abnormal status. For other input states and environment constraints, see [Precautions](#precautions).

### Non-Operator Overhead

If input preparation is inside the function under test, every warmup and formal sample repeats the related operations, which causes the collection result to include non-operator overhead. Python evaluates function arguments before it calls `ops_performance`. Therefore, the following collection method completes input preparation before formal sampling and measures only the single-operator duration:

```python
ops_performance(op, cpu_tensor.npu())
```

If you put `.npu()` inside the function under test, every warmup and formal sample performs input preparation and counts the related overhead in the scope under test:

```python
def target(cpu_tensor):
    return op(cpu_tensor.npu())

ops_performance(target, cpu_tensor)
```

The second collection method suits measuring a complete process that includes input preparation, but you should not compare it directly with a Baseline that measures only the operator. When you clarify the scope under test, you avoid attributing optimization gains or regressions incorrectly.

### Collection and Report Exceptions

When the function under test raises an exception, the performance comparison tool writes the current report first and then re-raises the original exception. After you set `details=True`, `Meta` records the exception type, error message, and traceback. When the error message contains `out of memory`, the tool records the internal state as OOM.

The tool handles the following situations separately:

| Situation | Handling |
| --- | --- |
| The `_perf` configuration is invalid | Raises `OpsPerfUsageError` |
| `torch.npu` or the profiler is unavailable | Raises `OpsPerfEnvironmentError` |
| A historical case is missing | Writes `MISSING_BASELINE` |
| In-process pairing is incomplete | Writes `INCOMPLETE_PAIR` when the process exits |
| The function under test fails | Saves the report and then re-raises the original exception |

Exception reports help you locate problems, but they cannot replace checks of the test environment and the function under test.

## Interface Parameters

This section lists the interface and configuration together, which helps you look them up quickly once you understand the usage process.

### Call Interface

```python
result = ops_performance(function, *args, _perf=None, **kwargs)
```

| Parameter | Type | Description |
| --- | --- | --- |
| `function` | Input | The function under test or another callable |
| `args`, `kwargs` | Input | Arguments passed to the function under test as-is |
| `_perf` | Input | Configuration dictionary for the performance comparison tool, not passed to the function under test |
| `result` | Output | Return value of the last formal call |

`set_perf(_perf=None, **kwargs)` sets process-level default configuration. A per-call configuration has higher priority than the global configuration.

### Configuration Parameters

For the `_perf` parameter configuration, see the following table:

| Configuration | Default Value | Description |
| --- | --- | --- |
| case_id | Name of the function under test | Non-empty test case identifier |
| warmup | 5 | Number of warmup calls, which must be a non-negative integer |
| repeat | 5 | Number of formal samples, which must be a positive integer |
| mode | `baseline` | `baseline` or `performance` |
| timer | `device` | `device`, `host`, or `both` |
| details | `False` | Whether to output detailed fields such as the verdict, baseline files, and Meta |
| flag | Empty | `baseline` or `candidate` for in-process comparison |
| baseline_files | Empty | Historical CSV path or list of paths |
| threshold_pct | 5.0 | Performance regression threshold |
| output_dir | Automatic | Custom output directory |
| metadata | Empty | User dictionary written to Meta |
| quiet | `False` | Whether to disable terminal prompts |
| synchronize_fn | Automatic | Custom synchronization function, mainly for testing or special environments |

`baseline_files` has higher priority than the in-process `flag` pairing logic. When you use performance mode, choose one comparison method explicitly to avoid reports that do not meet your expectations.

## Precautions

Before performance collection, ensure that the input state and run environment are consistent. Otherwise, the results may not be reproducible or comparable.

- The performance comparison tool does not check output precision. Therefore, you still need to verify the computation result separately after performance collection.
- The tool does not automatically copy or restore inputs. Therefore, an in-place operator causes subsequent samples to use modified data.
- The tool does not automatically restore the random state. Therefore, Baseline and Candidate should use the same random seed.
- A backward test requires you to manage gradients yourself, which prevents gradient accumulation from affecting the duration and memory.
- Baseline and Candidate should use the same input, shape, dtype, hardware and software environment.
- Baseline and Candidate should use the same timer, warmup, and repeat.
- When necessary, set `details=True` and `metadata` to record the environment and test case information.
- For results with obvious fluctuation, repeat the run to avoid drawing conclusions from a single data point.
- Host synchronization timing represents the latency of a single independent call and does not represent the throughput in an asynchronous pipeline scenario.
- Device time is the sum of kernel durations and does not include host dispatch overhead or the idle time between kernels in multiple streams.
