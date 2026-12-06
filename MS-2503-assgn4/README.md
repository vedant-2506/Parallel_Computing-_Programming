# Assignment 4 — MPI-Distributed Quick Sort

**Subject:** Parallel Computing / High Performance Computing  
**Language:** C++  
**Parallel technology:** MPI (Message Passing Interface)

## Problem statement

Sort the floating-point values listed in `input.txt` into ascending order and save them in `output.txt`. The input values are divided among MPI processes and each process sorts its own portion. The root process then gathers all portions and applies Quick Sort to the complete gathered array. Sorting is a useful parallel-computing example because portions can be sorted independently, although this implementation’s final root-only sort limits parallel benefit.

## Objective

- Implement Quick Sort using partitioning and recursion.
- Distribute data and collect sorted portions with MPI variable-count collectives.
- Observe the difference between parallel local work and a serial final stage.

## Concepts used

- **MPI process ranks:** Rank 0 reads input and writes output; all ranks sort local portions.
- **Even process count:** The program exits early for an odd number of processes.
- **`MPI_Bcast`:** Sends the element count to all ranks.
- **`MPI_Scatterv` / `MPI_Gatherv`:** Distribute uneven local array sizes and gather the sorted local arrays in their original partition order.
- **Quick Sort partition:** The last element is used as pivot; values less than or equal to it are moved before the pivot.

## Algorithm and working logic

1. All processes start MPI and verify that the process count is even.
2. Rank 0 reads the element count and values from `input.txt`; it aborts MPI if the file or required data is invalid.
3. Rank 0 broadcasts the count. The array is split into contiguous blocks; the first remainder ranks receive one extra element.
4. `MPI_Scatterv` distributes the blocks. Every rank runs `QusickSort` on its local block.
5. `MPI_Gatherv` returns those locally sorted blocks to rank 0.
6. Rank 0 runs `QusickSort` again on the entire gathered array, then writes the final ordered values to `output.txt`.

The root’s final sort is important: simply concatenating separately sorted blocks would not necessarily create a globally sorted sequence.

## Source code explanation

- `<mpi.h>`, `<vector>`, `<fstream>`, and `<iostream>` support MPI, dynamic arrays, file handling, and messages.
- `swap` exchanges two `double` values.
- `partition(vector<double>& arr, int start, int end)` selects `arr[end]` as pivot and returns its final index.
- `QusickSort(...)` recursively sorts the ranges on either side of the partition. The spelling `QusickSort` is the actual function name in the source.
- `n` is the number of values. `sendcounts` and `displs` describe the scatter/gather layout; `local_arr` holds each rank’s portion and `result` holds the gathered sequence on rank 0.
- Rank 0 checks the input count and values, then writes the heading `Sorted numbers:` and each sorted number. MPI input/output failures use `MPI_Abort`.

## Project file structure

```text
MS-2503-assgn4/
├── README.md
├── MS-2503-assgn4.cpp
├── input.txt
├── output.txt
├── expected_output.txt
└── quick                       # Existing executable; platform/build details are not specified
```

## Input format

The program reads `input.txt` from the current working directory. The first value is positive integer `n`; the next `n` values are read as `double`. The supplied file contains `n = 32` followed by 32 floating-point values, including negative values and decimals. The source checks that `n > 0` and that all `n` values can be read; it does not reject trailing data.

## Compilation and execution

Run from this assignment directory:

```bash
mpic++ -std=c++11 MS-2503-assgn4.cpp -o quicksort_mpi
mpirun -np 4 ./quicksort_mpi
```

The source requires an even MPI process count. `mpic++` must have access to MPI headers and libraries. The program reads `input.txt` and replaces `output.txt` in the current directory.

## Output

The existing `output.txt` and `expected_output.txt` show the sorted sequence:

```text
Sorted numbers:
-2.5
-1.1
0
0.75
1.2
2
2.25
3.14
3.3
4
4.4
5.25
5.5
6
6.75
7.05
7.7
8.8
9
10
10.1
11.8
12
12.6
13.3
14
15
15.5
16
18.2
19.9
21.4
```

The heading is followed by all 32 input values in nondecreasing order. The source’s default stream formatting omits unnecessary trailing decimal zeros.

## Complexity analysis

Let `n` be the number of values and `p` the process count. Each rank locally sorts about `n/p` values. With balanced partitions, the expected local Quick Sort work is `O((n/p) log(n/p))`, but the last-element pivot can cause `O((n/p)²)` worst-case local work. Rank 0 then sorts all `n` gathered values, adding expected `O(n log n)` or worst-case `O(n²)` work. Scatter/gather move `O(n)` values in aggregate. Thus the root’s final sort remains a serial bottleneck; no speedup is measured in the project.

## Advantages and limitations

- Local chunks can be sorted concurrently, and uneven input sizes are supported.
- A second full-array sort at rank 0 guarantees a globally sorted result.
- The final root-only sort repeats work and prevents this implementation from being a scalable distributed sorting algorithm.
- Last-element pivot selection has poor worst-case behavior for certain inputs.
- An even process count is enforced though not required by Quick Sort itself; no performance comparison is included.

## Learning outcomes

This assignment shows how to parallelize independent local sorts, transfer varying data counts, and reason about the serial merge/finalization bottleneck in a parallel algorithm.

## Troubleshooting

- **Odd process count error:** Use an even count, such as `-np 2` or `-np 4`.
- **Input-file error:** Run from the folder containing `input.txt`; ensure the count is positive and followed by that many numeric values.
- **MPI compiler/runtime missing:** Install/configure MPI and its development package.
- **Large or already ordered inputs take a long time:** This implementation uses a last-element pivot and sorts the entire gathered array on rank 0; this is a code limitation, not an MPI launch problem.
