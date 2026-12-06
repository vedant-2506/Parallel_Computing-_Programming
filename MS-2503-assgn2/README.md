# Assignment 2 — Parallel Numerical Integration with Simpson’s 3/8 Rule

**Subject:** Parallel Computing / High Performance Computing  
**Language:** C++  
**Parallel technology:** MPI (Message Passing Interface)

## Problem statement

Approximate the definite integral of `f(x) = x²e⁻ˣ` over `[0, 4]` using the composite Simpson’s 3/8 rule. The program evaluates three fixed interval counts (`16`, `24`, and `36`). The interior evaluation points can be split among MPI processes, making this a straightforward example of parallel numerical integration.

## Objective

- Apply a numerical integration rule to a fixed function and interval.
- Divide interior points between processes, including when the division is uneven.
- Combine weighted local sums with MPI reduction.

## Concepts used

- **MPI ranks:** Each process calculates a section of the interior points.
- **Balanced block distribution:** `base` and `rem` divide the `n - 1` interior indices. The first `rem` ranks receive one additional point.
- **Composite Simpson’s 3/8 rule:** The endpoints have weight 1; interior points whose index is divisible by 3 have weight 2, and other interior points have weight 3.
- **`MPI_Reduce`:** Adds local weighted sums at rank 0.
- **Interval constraint:** Simpson’s 3/8 rule requires the number of subintervals to be divisible by 3. The code skips an invalid interval count. It also explicitly requires an even MPI process count.

## Algorithm and working logic

1. All ranks initialize MPI and check that the process count is even.
2. The program uses `a = 0`, `b = 4`, and the fixed interval counts `16`, `24`, and `36`.
3. For each count `n`, if `n` is not divisible by 3, rank 0 reports that the rule is inapplicable and the iteration is skipped. Thus, `16` is skipped; `24` and `36` are processed.
4. It computes the step size `h = (b - a) / n`, then assigns each rank a contiguous range of interior indices from `1` to `n - 1`.
5. Each rank evaluates `f(x_i)` for its assigned indices, where `x_i = a + ih`, and applies the appropriate factor 2 or 3.
6. `MPI_Reduce` sums the weighted interior contributions. Rank 0 adds the two endpoint values and multiplies by `3h/8`.
7. Rank 0 prints the approximation for each valid interval count.

The implemented formula is

```text
Integral ≈ (3h/8) [ f(x0) + f(xn)
                    + 3 Σ f(xi) for interior i not divisible by 3
                    + 2 Σ f(xi) for interior i divisible by 3 ]
```

where `h = (b - a) / n`.

## Source code explanation

- `function(double x)` returns `x*x*exp(-x)`.
- `<mpi.h>` provides MPI, `<cmath>` provides `exp`, and `<iostream>` prints results. `<vector>` is included but not used in the computation.
- `intervals` holds the fixed test counts. `base`, `rem`, `part`, `start`, and `end` describe each rank’s interior-point range.
- Each rank accumulates `local_sum`; `global_sum` receives the reduction on rank 0.
- The rank-0 branch adds the endpoints and applies the rule’s scale factor. `MPI_Finalize` ends MPI.
- There is no file input, command-line argument parsing, or explicit error exit for an invalid interval count; that case is reported and skipped.

## Project file structure

```text
MS-2503-assgn2/
├── README.md
├── MS-2503-assgn2.cpp
└── sim                         # Existing executable; platform/build details are not specified
```

## Input format

No user input or input file is used. The function, integration bounds, and interval counts are constants in the source.

## Compilation and execution

Run from this assignment directory:

```bash
mpic++ -std=c++11 MS-2503-assgn2.cpp -o sim_mpi
mpirun -np 4 ./sim_mpi
```

The example uses four MPI processes; the implementation requires an even process count. An MPI compiler wrapper, headers, and runtime are required.

## Output

There is no captured output file in this folder. The program prints a “not applicable” message for `N = 16`, then prints the Simpson 3/8 approximation for `N = 24` and `N = 36`. Numerical output values are not included here because no run output is available in the project files.

## Complexity analysis

For an interval count `n`, the processes collectively evaluate `n - 1` interior points, for `O(n/p)` function evaluations per process when evenly distributed. Rank 0 performs constant additional endpoint work. A reduction communicates one floating-point subtotal per rank; its implementation-dependent cost is additional to the computation. The program processes the three fixed cases sequentially, not concurrently.

## Advantages and limitations

- Interior function evaluations are independent and distributed with remainder-aware balancing.
- The implementation applies the composite 3/8 weights directly and reduces only partial sums.
- It evaluates only the function and interval cases hard-coded in the source.
- The even-process restriction is not mathematically required by this numerical method.
- No serial reference, timing, input validation workflow, or performance measurements are provided.

## Learning outcomes

This assignment illustrates parallelizing independent numerical evaluations, assigning contiguous point ranges, applying quadrature weights, and reducing a floating-point result.

## Troubleshooting

- **Odd process count rejected:** Use an even `-np` value.
- **`mpi.h` or `mpic++` missing:** Install an MPI implementation and its development files.
- **No result for `N = 16`:** This is expected: 16 is not divisible by 3, so the program skips that case.
- **Different final decimal digits:** Floating-point reduction order can vary with process count or MPI implementation.


