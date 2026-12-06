# Assignment 1 — Parallel Sum of the First N Natural Numbers

**Subject:** Parallel Computing / High Performance Computing  
**Language:** C++  
**Parallel technology:** MPI (Message Passing Interface)

## Problem statement

Given a positive integer `N`, calculate `1 + 2 + ... + N`. Rank 0 reads `N`, and all MPI processes cooperate to calculate the sum. This is a useful introductory parallel problem because the sequence can be split into independent pieces and each process can sum its own piece before the partial results are combined.

## Objective

- Initialize an MPI program and identify each process by its rank.
- Distribute uneven workloads across processes.
- Use a collective reduction to combine partial sums.

## Concepts used

- **MPI rank and communicator:** Each process obtains its rank and the total process count in `MPI_COMM_WORLD`. The rank identifies a process; rank 0 handles input and reports the final result.
- **Broadcast (`MPI_Bcast`):** Rank 0 sends `N` to every process so all processes can compute consistent data distribution sizes.
- **Variable scatter (`MPI_Scatterv`):** Rank 0 distributes consecutive portions of the sequence. `counts` and `displs` describe each portion; the first `N % p` ranks receive one extra value when `N` is not divisible by process count `p`.
- **Reduction (`MPI_Reduce`):** `MPI_SUM` combines each process's local sum at rank 0.
- **Process-count restriction:** The program explicitly rejects an odd number of MPI processes; use a positive even count.

## Algorithm and working logic

1. All processes initialize MPI and obtain their rank and the world size.
2. If the process count is odd, rank 0 prints an error and all processes finalize.
3. Rank 0 reads a positive `N`; `MPI_Bcast` distributes it.
4. Rank 0 constructs the sequence `1, 2, ..., N`.
5. The program calculates a balanced `counts`/`displs` layout and uses `MPI_Scatterv` to send each process its segment.
6. Each process sums its local segment.
7. `MPI_Reduce` adds the local sums and returns the total to rank 0, which prints it.

Mathematically, the result is

```text
S = sum(i, i = 1..N) = N(N + 1) / 2
```

The program computes the sum by iterating over the distributed values; it does not use this closed-form formula.

## Source code explanation

- `main` contains the complete workflow; there are no additional user-defined functions.
- `<mpi.h>` supplies MPI operations, `<vector>` stores the sequence and per-rank portions, and `<iostream>` handles terminal input/output.
- `rank`, `size`, `counts`, `displs`, `local_A`, `local_sum`, and `global_sum` manage process identity, distribution, and aggregation.
- Rank 0 reads `n` and fills `A[i] = i + 1`. All processes calculate a local sum after scattering.
- `MPI_Finalize` ends the MPI environment. Invalid `N` and odd process counts print an error and return after finalization; the program does not set a nonzero exit code for these input errors.

## Project file structure

```text
MS-2503-assgn/
├── README.md
├── MS-2503-assgn1.cpp
└── sum                         # Existing executable; platform/build details are not specified
```

## Input format

There is no input file. Rank 0 prompts for one positive integer `N` on standard input. The code checks `N > 0`. Its integer-based storage and accumulation can overflow for sufficiently large inputs; no explicit upper bound or overflow check is implemented.

## Compilation and execution

Run these commands from this assignment directory. The executable name below deliberately differs from the existing `sum` file.

```bash
mpic++ -std=c++11 MS-2503-assgn1.cpp -o sum_mpi
mpirun -np 4 ./sum_mpi
```

`mpic++` compiles the MPI C++ program, and `mpirun -np 4` starts four processes. Use an even process count; provide `N` when prompted. An MPI implementation with its development headers and runtime is required.

## Output

There is no saved output file in this folder. The program prints a local subtotal from each rank and, from rank 0, a final line of the form:

```text
Sum of N natural numbers is <computed total>
```

The rank-local lines may appear in a different order between runs. The final value is the sum of all the local subtotals.

## Complexity analysis

Let `p` be the number of processes. Each process sums about `N/p` values, so the local summation work is `O(N/p)`. Rank 0 also initializes all `N` values (`O(N)`) and the program stores the full vector `A` on every process, although only rank 0 populates it. The local and root vectors together use `O(N)` storage per process in the current implementation. Scatter and reduction add communication overhead; its exact cost depends on the MPI implementation and machine.

## Advantages and limitations

- The independent additions are distributed, and an MPI reduction provides a simple global result.
- The remainder-aware partition keeps the assigned element counts balanced when `N` is not divisible by `p`.
- The program requires an even process count despite the algorithm itself not needing this restriction.
- The complete sequence is allocated on every process, although only rank 0 initializes it; this consumes more memory than necessary.
- Integer overflow is not checked, and no timing or serial comparison is implemented.

## Learning outcomes

This assignment demonstrates MPI setup, ranks, broadcasting, uneven data distribution, local computation, and reduction of partial results.

## Troubleshooting

- **Odd process count:** Run with an even `-np` value, such as `-np 2` or `-np 4`.
- **`mpi.h` or `mpic++` not found:** Install/configure an MPI implementation and its development package, then reopen the terminal if needed.
- **Unexpected or invalid answer:** Enter a positive integer and consider the range of `int` when choosing `N`.
- **Prompt does not appear:** Only rank 0 reads input; check the terminal running `mpirun`.
