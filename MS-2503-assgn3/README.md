# Assignment 3 — MPI Matrix–Vector Multiplication

**Subject:** Parallel Computing / High Performance Computing  
**Language:** C++  
**Parallel technology:** MPI (Message Passing Interface)

## Problem statement

Given an `n × m` matrix `A` and a vector `B` of length `m`, calculate the product `y = A × B`, producing one result for each matrix row. The program reads the matrix and vector from a file, distributes matrix rows among processes, and writes the result vector to a file. Rows can be calculated independently, which makes the operation suitable for parallel execution.

## Objective

- Distribute matrix rows with `MPI_Scatterv`.
- Share a common input vector with all processes.
- Gather independently calculated row results into the final vector.
- Read and write structured data using C++ file streams.

## Concepts used

- **Rank 0 input and output:** The root process reads `input.txt`, owns the complete input matrix, and writes `output.txt`.
- **Broadcast (`MPI_Bcast`):** The dimensions and vector `B` are sent to every process.
- **Row-wise decomposition:** Each process receives a contiguous set of matrix rows. When `n` is not divisible by `p`, the first `n % p` ranks receive one extra row.
- **Variable scatter/gather:** `MPI_Scatterv` distributes different row counts; `MPI_Gatherv` collects the corresponding number of output elements from each rank.

## Algorithm and working logic

1. MPI starts; rank 0 opens `input.txt`, reads `n` and `m`, then reads `n × m` matrix elements followed by `m` vector elements.
2. Rank 0 broadcasts both dimensions. Other ranks allocate storage for `B`, and all ranks receive the vector through `MPI_Bcast`.
3. The code calculates row counts and matrix-element displacements. Each process receives its row block with `MPI_Scatterv`.
4. For each local row `i`, a process calculates the dot product:

   ```text
   y_i = Σ(A[i, j] × B[j]), for j = 0..m-1
   ```

5. `MPI_Gatherv` collects the local result segments at rank 0 in row order.
6. Rank 0 writes a heading and one result value per line to `output.txt`.

```text
Rank 0: reads A and B
          │ broadcast dimensions and B
          ├── row block → each rank calculates its y entries
          └── MPI_Gatherv ← local y segments
Rank 0: writes the complete y vector
```

## Source code explanation

- The source includes `<mpi.h>`, `<vector>`, `<fstream>`, and `<iostream>` for MPI, dynamic arrays, file I/O, and messages.
- `n` is the row count and `m` is the column count / vector length. `matrix_A` stores the row-major matrix, while `vector_B` stores the input vector.
- Rank 0 checks that the file opens, dimensions are positive, and enough matrix/vector values can be read. Failures call `MPI_Abort`.
- `sendcounts` and `displs` are in matrix elements (`rows * m`); the gather arrays are in result elements (`rows`).
- `local_A` stores each rank’s matrix rows; `local_x` stores that rank’s output rows. Rank 0’s `y` receives all outputs.
- Output creation failure also calls `MPI_Abort`. On success, the program prints a brief confirmation and finalizes MPI.

## Project file structure

```text
MS-2503-assgn3/
├── README.md
├── MS-2503-assgn3.cpp
├── input.txt
├── output.txt
├── expected_output.txt
└── mul                         # Existing executable; platform/build details are not specified
```

## Input format

The program expects `input.txt` in the current working directory (run it from this folder). The first line contains `n m`; the following `n × m` integers are matrix rows in row-major order, followed by `m` integer vector entries.

The supplied file starts with `12 9`, contains 12 rows of 9 values, then the vector `2 4 6 8 3 6 4 5 7`. The code checks positive dimensions and the presence of the required values. It does not check for trailing extra values or guard against integer overflow in the dot products.

## Compilation and execution

Run from this assignment directory so the fixed filename `input.txt` resolves:

```bash
mpic++ -std=c++11 MS-2503-assgn3.cpp -o matrix_vector_mpi
mpirun -np 4 ./matrix_vector_mpi
```

The process count is not restricted by the source. An MPI compiler wrapper, headers, and runtime are required. The root process creates or replaces `output.txt`.

## Output

Both `output.txt` and `expected_output.txt` contain the same supplied result:

```text
Result of Matrix-Vector Multiplication
242
647
1052
1457
1862
2267
2672
3077
3482
3887
4292
4697
```

The heading identifies the operation; each subsequent line is one element of `y`, in matrix row order. The source writes exactly this heading and one integer result per line.

## Complexity analysis

For an `n × m` matrix, the arithmetic work is `O(nm)` overall, or approximately `O(nm/p)` per process under balanced row distribution. Rank 0 reads and stores the full matrix (`O(nm)` memory); each rank also allocates the full `matrix_A` vector object, though only rank 0 fills it. Each process stores about `O(nm/p + n/p + m)` local matrix, result, and vector data. The vector broadcast communicates `m` values to each process, the scatter distributes `nm` matrix values, and the gather returns `n` results; actual communication cost depends on the MPI implementation.

## Advantages and limitations

- Rows are independent, and uneven row counts are handled by the variable-count collectives.
- The shared vector is broadcast once, rather than sent for every row.
- Input and output dimensions are fixed by the file format and use `int` arithmetic.
- The root process reads and initially stores the entire matrix, which limits root memory scalability.
- There is no timing, serial comparison, or overflow detection.

## Learning outcomes

This assignment demonstrates row-based data decomposition, broadcasting shared data, variable-size scatter/gather, file-based input validation, and distributed matrix-vector arithmetic.

## Troubleshooting

- **Input file cannot be opened:** Run the executable with this folder as the working directory and ensure `input.txt` is present.
- **Invalid-dimension/data message:** Confirm the first two values are positive `n m`, followed by exactly enough matrix and vector values.
- **`mpirun` or `mpic++` unavailable:** Install and configure an MPI implementation with development headers.
- **Output appears stale:** Check the execution’s working directory; the program writes `output.txt` relative to it.
