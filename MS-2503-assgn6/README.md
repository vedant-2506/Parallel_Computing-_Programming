# Assignment 6 — Cannon’s Parallel Matrix Multiplication

**Subject:** Parallel Computing / High Performance Computing  
**Language:** C++  
**Parallel technology:** MPI (Message Passing Interface), including a 2D Cartesian process topology

## Problem statement

Multiply two square `n × n` integer matrices, `C = A × B`, and write the resulting matrix to `output.txt`. The program uses Cannon’s algorithm: processes are arranged in a square grid, each owns matrix blocks, and neighboring processes shift blocks between multiplication stages. This algorithm demonstrates communication-aware matrix decomposition for distributed-memory systems.

## Objective

- Partition matrices into equal two-dimensional blocks.
- Create a periodic Cartesian communicator for grid-neighbor communication.
- Implement Cannon’s initial alignment, local block multiplication, and cyclic block shifts.
- Collect and reconstruct the product matrix.

## Concepts used

- **Process-grid constraints:** The process count `p` must be a perfect square, `p < n`, and `n` must be divisible by `sqrt(p)`.
- **Cartesian topology (`MPI_Cart_create`):** Processes are organized as a periodic `q × q` grid, where `q = sqrt(p)`. Periodic dimensions wrap at grid edges.
- **Block distribution:** Each process owns a `(n/q) × (n/q)` block from each matrix. Rank 0 packs blocks before scattering.
- **Initial skew:** Matrix A blocks shift left according to process-row coordinate; matrix B blocks shift upward according to process-column coordinate.
- **Neighbor shifts:** `MPI_Cart_shift` determines neighbors; `MPI_Sendrecv_replace` exchanges each local block without separate send and receive buffers.
- **Gather and reconstruction:** Rank 0 gathers result blocks and places each at the matrix coordinates corresponding to that process’s Cartesian coordinates.

## Algorithm and working logic

1. Rank 0 reads `n`, matrix A, and matrix B from `input.txt`. It validates the data, checks that `p` is a perfect square, checks `p < n`, and checks that `n` is divisible by `q = sqrt(p)`.
2. The validation status is broadcast. On success, ranks receive `n` and `q` and create a periodic `q × q` Cartesian communicator.
3. Rank 0 packs corresponding square blocks of A and B and scatters one block of each matrix to every process.
4. Each process performs the initial skew: its A block is shifted left by its process-row coordinate; its B block is shifted up by its process-column coordinate.
5. For each of the `q` stages, every process multiplies its current local A and B blocks and accumulates the products in its local C block.
6. Between stages, A blocks shift left by one neighbor and B blocks shift up by one neighbor. Periodic topology makes these shifts wrap around the grid.
7. `MPI_Gather` returns all C blocks to rank 0. Rank 0 reconstructs the complete matrix and writes it to `output.txt`.
8. The program frees the Cartesian communicator and finalizes MPI.

For each local block, the multiplication uses the standard dot-product rule:

```text
C[i,j] = Σ(A[i,k] × B[k,j]), for k = 0..n-1
```

The sum is accumulated over stages while the required A/B block pairs move through the process grid.

```text
Initial block skew → [local multiply] → shift A left / B up
                    → [local multiply] → shift A left / B up
                    → ... for q stages → gather C blocks
```

## Source code explanation

- `<mpi.h>` provides MPI and Cartesian-topology operations. `<cmath>` supports square-root calculation, `<fstream>` handles files, `<iostream>` reports errors/status, and `<vector>` stores matrices and blocks.
- `isPerfectSquare(int value, int &root)` calculates and corrects an integer square root, then checks whether the process count is a perfect square.
- `worldRank` and `processCount` refer to `MPI_COMM_WORLD`; `rank` and `coordinates` refer to the Cartesian communicator `Vedant`.
- `matrixA` and `matrixB` are root-side full matrices. `packedA` and `packedB` arrange blocks in process-rank order. `localA`, `localB`, and `localC` hold each process’s current blocks.
- `blockSize = n / gridSize`; `elementsPerBlock` is the element count in one square block.
- Initial skew and stage shifts use `MPI_Cart_shift` with directions for columns or rows and `MPI_Sendrecv_replace` with distinct message tags.
- Rank 0 validates file contents and writes the final matrix. An output-file creation failure is printed but does not abort MPI or change the program’s final return status.

## Project file structure

```text
MS-2503-assgn6/
├── README.md
├── MS-2503-assgn6.cpp
├── input.txt
├── output.txt
└── cannon                      # Existing executable; platform/build details are not specified
```

## Input format

The program reads `input.txt` from the current working directory. The first integer is dimension `n`; the next `n²` integers are matrix A in row-major order, followed by `n²` integers for matrix B in row-major order.

The supplied file has `n = 6`, followed by two `6 × 6` matrices. The code checks positive `n`, sufficient values for both matrices, a perfect-square process count, `p < n`, and divisibility by `sqrt(p)`. It does not reject trailing values or check arithmetic overflow in `long long`.

## Compilation and execution

Run from this assignment directory. The new executable name avoids overwriting the existing `cannon` file.

```bash
mpic++ -std=c++11 MS-2503-assgn6.cpp -o cannon_mpi
mpirun -np 4 ./cannon_mpi
```

Four processes create a `2 × 2` grid and satisfy the supplied case’s constraints (`n = 6`). Counts such as 1 or 9 also form square grids, but all constraints must be met. An MPI implementation with compiler wrapper, headers, and runtime is required.

## Output

The existing `output.txt` contains the matrix product:

```text
Matrix product (A x B), dimension 6 x 6
90 111 132 90 111 132
234 291 348 234 291 348
378 471 564 378 471 564
522 651 780 522 651 780
666 831 996 666 831 996
810 1011 1212 810 1011 1212
```

The first line identifies the operation and dimensions. Each following line is one row of `C`. On successful output, rank 0 also reports the process count/grid and output filename to the terminal.

## Complexity analysis

With `p = q²` processes and block side `b = n/q`, each process performs `q` local block multiplications, each costing `O(b³)`. This gives `O(qb³) = O(n³/p)` arithmetic per process. Each process exchanges `O(q)` blocks over the stages, each containing `b²` values, for `O(qb²) = O(n²/√p)` communicated values per process, excluding initial distribution and final collection. Each process stores three local blocks (`O(n²/p)` memory); rank 0 also stores the full input matrices, packed blocks, gathered blocks, and reconstructed result (`O(n²)` memory). Communication time depends on network and MPI implementation.

## Advantages and limitations

- The 2D block layout and neighbor shifts expose parallelism in matrix multiplication and reuse blocks over multiple multiply stages.
- The process grid and matrix divisibility constraints are strict; unsupported combinations are rejected.
- Rank 0 temporarily holds full matrices and packed/gathered data, which increases its memory requirement.
- The implementation uses integer matrix data and `long long` products/accumulation; overflow is not checked.
- No timing, serial comparison, or scalability experiment is included.

## Learning outcomes

This assignment demonstrates two-dimensional data decomposition, Cartesian process topology, periodic neighbor communication, block matrix multiplication, and reconstruction of distributed results.

## Troubleshooting

- **Process count is not a perfect square:** Choose a square `-np` value, such as 1, 4, or 9.
- **`p < n` fails:** Run with fewer processes than the matrix dimension.
- **Dimension divisibility fails:** Ensure `n` is divisible by `sqrt(p)`. For `n = 6`, `p = 4` is valid.
- **Input error:** Run from the assignment folder and check that `input.txt` contains `n`, then both complete matrices.
- **MPI compiler/runtime missing:** Install and configure an MPI implementation and its development headers.
