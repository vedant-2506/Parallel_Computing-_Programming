# Assignment 5 — Distributed Gaussian Elimination with Partial Pivoting

**Subject:** Parallel Computing / High Performance Computing  
**Language:** C++  
**Parallel technology:** MPI (Message Passing Interface)

## Problem statement

Solve a system of `n` linear equations in `n` unknowns. The input is an augmented matrix containing the coefficients and right-hand-side values. MPI processes own groups of rows and cooperate to perform Gaussian elimination with partial pivoting. The resulting upper-triangular system is solved by back substitution on rank 0.

## Objective

- Distribute rows of an augmented matrix among MPI processes.
- Select pivot rows robustly using partial pivoting.
- Coordinate pivot selection, row exchanges, and elimination across processes.
- Gather the reduced system and solve it with back substitution.

## Concepts used

- **One-dimensional row distribution:** Consecutive rows are distributed across processes; the first `n % p` ranks get one additional row.
- **`MPI_Scatterv` / `MPI_Gatherv`:** Move unequal numbers of augmented-matrix rows from and back to rank 0.
- **Partial pivoting with `MPI_MAXLOC`:** Each rank finds the largest absolute pivot-column value among its eligible rows. `MPI_Allreduce` chooses the global maximum and associated row index.
- **Pivot-row ownership and exchange:** The program identifies which rank owns the current and selected rows. If they differ, the two owners exchange row data using `MPI_Sendrecv`.
- **Pivot broadcast:** `MPI_Bcast` sends the selected row to all processes so each can eliminate its local rows.
- **Back substitution:** Rank 0 solves the upper-triangular system from the last equation upward.

## Algorithm and working logic

1. Rank 0 reads positive dimension `n` and the `n × (n + 1)` augmented matrix from `input.txt`.
2. The dimension is broadcast. The program requires `p < n`; otherwise it aborts.
3. The augmented matrix is split by contiguous rows and distributed with `MPI_Scatterv`. Each process records its first global row.
4. For each pivot column `k` from `0` to `n - 2`:
   1. Each process finds its eligible row with the greatest absolute value in column `k`.
   2. `MPI_Allreduce` with `MPI_MAXLOC` selects a global pivot row.
   3. If the selected pivot belongs to a different row, the owning process or processes swap the full augmented rows.
   4. The owner broadcasts the pivot row.
   5. Each process eliminates column `k` from its locally owned rows below the pivot.
5. `MPI_Gatherv` assembles the upper-triangular matrix at rank 0.
6. Rank 0 performs back substitution, prints the matrix and solution, and writes both to `output.txt`.

For a pivot `k`, a row `i > k` is updated using

```text
factor = A[i,k] / A[k,k]
A[i,j] = A[i,j] - factor × A[k,j], for j = k..n
```

The implementation sets the eliminated entry `A[i,k]` to zero and updates the remaining entries.

## Source code explanation

- The source uses `<mpi.h>` for distributed operations, `<vector>` for matrix storage, `<fstream>` for input/output, `<iomanip>` for formatting, and `<cmath>` for absolute-value checks.
- `n` is the system size. The augmented matrix is stored row-major with `n + 1` columns per row. `A_local` stores the rows owned by a rank; `pivot_row` stores the current row shared across ranks.
- `sendcounts`, `displs`, and `row_start` describe distribution and global row ownership.
- During elimination, `local_max` and `local_pivot` identify a rank’s candidate; `MPI_DOUBLE_INT` with `MPI_MAXLOC` produces the global candidate.
- Pivots below `1e-12` are treated as singular. Rank 0 prints the singular-system message and calls `MPI_Abort`.
- After gathering, rank 0 computes `x` backwards, formats console output to four decimal places, and writes the matrix/solution to `output.txt` with six decimal places. Values with magnitude below `1e-9` are printed as zero.
- Input, output, invalid dimensions, and singular-system failures are reported; several failure paths abort the MPI communicator.

## Project file structure

```text
MS-2503-assgn5/
├── README.md
├── MS-2503-assgn5.cpp       # Gaussian elimination program documented above
├── MS-2503-assgn2.cpp       # Additional Simpson 3/8 MPI source; relationship to this assignment is unspecified
├── input.txt
├── output.txt
├── expected_output.txt
└── MS-2503-assgn5           # Existing executable; platform/build details are not specified
```

The additional `MS-2503-assgn2.cpp` contains another Simpson 3/8 integration program, not Gaussian elimination. Its code uses MPI and the same function and fixed interval counts as the program in assignment 2, but it does not enforce an even process count and prints each rank’s index range. The project files do not explain why this source is present in assignment 5. Compile it separately only if you intend to run that integration program.

## Input format

The main Gaussian-elimination program reads `input.txt` from its current working directory. The first integer is `n`; it is followed by `n` rows of `n + 1` floating-point values. The last entry of each row is that equation’s right-hand side.

The supplied file has `n = 6` and six rows of seven values. The program requires `n > 0`, enough matrix values, and `p < n`. It does not validate whether trailing extra values exist.

## Compilation and execution

Run from this assignment directory. The executable name avoids overwriting the existing `MS-2503-assgn5` file.

```bash
mpic++ -std=c++11 MS-2503-assgn5.cpp -o gaussian_mpi
mpirun -np 4 ./gaussian_mpi
```

For the supplied `n = 6`, four processes satisfy `p < n`. Other positive process counts below `n` are allowed. MPI headers, an MPI compiler wrapper, and a runtime are required.

The additional integration source can be built and run independently:

```bash
mpic++ -std=c++11 MS-2503-assgn2.cpp -o simpson_mpi
mpirun -np 4 ./simpson_mpi
```

## Output

The existing `output.txt` and `expected_output.txt` contain the following six-variable solution (the source writes six decimal places):

```text
Solution:
x1 = -1.610390
x2 = 3.285714
x3 = 1.831169
x4 = 4.350649
x5 = 5.896104
x6 = 4.480519
```

The complete files also include the upper-triangular augmented matrix. The program prints the same solution to the terminal with four digits after the decimal point.

## Complexity analysis

The elimination performs `O(n³)` arithmetic overall. With rows divided among `p` processes, the elimination work is approximately `O(n³/p)` per process for balanced rows; pivot search, row update, and broadcast occur for each of `O(n)` pivot steps. Each step includes a scalar `MPI_Allreduce`, a pivot-row broadcast of `O(n)` values, and, when pivot owners differ, an `O(n)` row exchange. These communication costs are additional and implementation-dependent. Rank 0 performs `O(n²)` back substitution after gathering. Each process stores `O(n²/p)` matrix entries plus an `O(n)` pivot row; rank 0 also stores the full matrix.

## Advantages and limitations

- Partial pivoting improves numerical robustness compared with selecting the diagonal pivot unconditionally.
- The row-wise distribution permits elimination work to run on multiple processes.
- Each pivot step requires global coordination and a broadcast, so communication may dominate for small matrices.
- Rank 0 reads and eventually stores the full matrix and performs the final back substitution.
- The singularity threshold is fixed at `1e-12`; numerical conditioning is not estimated, and no residual check or benchmark is provided.
- `n` must exceed the number of processes.

## Learning outcomes

This assignment demonstrates row partitioning for a dependent numerical algorithm, distributed pivot selection, MPI collectives and point-to-point row exchange, elimination, and serial back substitution.

## Troubleshooting

- **`p < n` validation fails:** Use fewer MPI processes than the matrix dimension. For the supplied six-dimensional system, `-np 4` is valid.
- **Input error:** Run from the directory containing `input.txt`; ensure the first value is `n` and that `n(n + 1)` matrix values follow.
- **Singular-system message:** The chosen input has a pivot below the source’s `1e-12` threshold; the program aborts instead of returning a solution.
- **MPI tools missing:** Install an MPI implementation and development headers.
- **Output file does not update:** Check the working directory and whether it is writable.
