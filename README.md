# Parallel Computing and High Performance Computing

This repository contains six practical assignments completed for the **Parallel Computing / High Performance Computing (HPC)** subject. The assignments are implemented in C++ with MPI and cover distributed reductions, numerical integration, sorting, linear-system solving, and matrix operations.

## About this repository

Each assignment is a separate folder with its source code and, where provided, input, output, expected-output, or executable files. The programs use MPI processes in a distributed-memory style: each process has a rank, works on its assigned data, and coordinates with other processes through MPI communication.

The implementations include broadcasts, variable-count scatter/gather operations, reductions, point-to-point exchanges, and a Cartesian process topology. They all use C++ and MPI; no OpenMP or other parallel framework was found in the assignment sources.

## What is parallel computing?

Parallel computing divides a computation into parts that can execute at the same time. A sequential program performs its work in one stream of execution; a parallel program uses multiple execution units to work on different parts and combine their results.

In these assignments, each MPI **process** is a separate program instance with its own memory. MPI assigns each instance a **rank** (an identifier) and provides communication operations to share data or combine results. This differs from a **thread**, which is an execution path inside a process and typically shares that process’s memory. The programs here use processes rather than OpenMP threads.

Processes need **communication** to exchange input, intermediate values, or results. They may also need **synchronization** so they perform communication steps in a compatible order. Parallelism can reduce the time for suitable workloads, but communication costs, workload imbalance, root-process bottlenecks, and coordination overhead can limit the benefit. The project contains no measured speedup results.

## What is High Performance Computing?

High Performance Computing uses powerful computers and parallel methods to solve computationally demanding problems. HPC is used in areas such as weather and climate modeling, scientific simulation, engineering, medical research, and large-scale data analysis. Parallel computing is a core HPC technique: many processors cooperate on parts of a large computation, while the program manages data distribution and communication.

## Technologies and tools

| Technology | Evidence and role |
|---|---|
| C++ | All six primary programs are `.cpp` source files. |
| MPI | All six primary programs include MPI and use `MPI_Init`, ranks, and MPI communication. |
| MPI compiler wrapper (`mpic++`) | Recommended way to compile the MPI source files; exact compiler/MPI distribution used to build the existing executables is not recorded. |
| Terminal and a Linux-compatible MPI runtime | Commands in the assignment guides use `mpirun`; no specific operating system or MPI distribution is declared by the source. |

No OpenMP implementation was found.

## Assignment overview

| Assignment | Folder | Problem / algorithm | Main concept | Source file |
|---|---|---|---|---|
| 1 | [MS-2503-assgn](./MS-2503-assgn/README.md) | Sum the first `N` natural numbers by local summation | `MPI_Bcast`, `MPI_Scatterv`, `MPI_Reduce` | `MS-2503-assgn1.cpp` |
| 2 | [MS-2503-assgn2](./MS-2503-assgn2/README.md) | Approximate `∫₀⁴ x²e⁻ˣ dx` with composite Simpson’s 3/8 rule | Distribute interior points and reduce weighted sums | `MS-2503-assgn2.cpp` |
| 3 | [MS-2503-assgn3](./MS-2503-assgn3/README.md) | Multiply a matrix by a vector | Row distribution, vector broadcast, variable scatter/gather | `MS-2503-assgn3.cpp` |
| 4 | [MS-2503-assgn4](./MS-2503-assgn4/README.md) | Sort floating-point values using local and root Quick Sort | Parallel local sorting and root-side final sorting | `MS-2503-assgn4.cpp` |
| 5 | [MS-2503-assgn5](./MS-2503-assgn5/README.md) | Solve a linear system with Gaussian elimination and partial pivoting | Distributed rows, `MPI_MAXLOC`, pivot exchange and broadcast | `MS-2503-assgn5.cpp` |
| 6 | [MS-2503-assgn6](./MS-2503-assgn6/README.md) | Multiply two square matrices using Cannon’s algorithm | 2D Cartesian process grid and cyclic block shifts | `MS-2503-assgn6.cpp` |

## Assignment summaries

1. **Parallel sum:** Rank 0 creates the sequence, distributes values, and collects local sums with a reduction. The program prints per-rank subtotals and the total.
2. **Numerical integration:** MPI ranks evaluate subsets of the interior sample points for a fixed function. The program reports Simpson 3/8 approximations for interval counts 24 and 36; it skips 16 because the count is not divisible by 3.
3. **Matrix–vector multiplication:** Processes calculate products for subsets of matrix rows. Rank 0 writes the resulting vector to `output.txt`.
4. **Quick Sort:** Processes sort local chunks, after which rank 0 sorts the gathered full array and saves the ordered values. The final global sort is a serial stage.
5. **Gaussian elimination:** Matrix rows are distributed; processes select and exchange pivots, eliminate local rows, and return the triangular system to rank 0 for back substitution. The solution and triangular matrix are saved to a file.
6. **Cannon matrix multiplication:** Processes on a square periodic grid multiply and cyclically shift matrix blocks. Rank 0 reconstructs and writes the product matrix.

Detailed algorithms, formats, and limitations are documented in each linked assignment README.

## Learning journey

The six assignments explore different parallel patterns rather than a single shared algorithm. The sum and integration programs introduce partitioning independent work and reducing partial values. Matrix–vector multiplication shows row-wise distribution and result collection. The Quick Sort program demonstrates both independent local work and the limitation of a serial final stage. Gaussian elimination introduces dependent computation, pivot selection, and coordination at each step. Cannon’s algorithm uses a two-dimensional process layout and repeated neighbor communication.

This sequence is a set of varied practical exercises; the source files do not establish that the assignments were designed as a strictly increasing complexity progression.

## Repository structure

```text
Parallel_Computing _Programming/
├── README.md
├── MS-2503-assgn/
│   ├── README.md
│   ├── MS-2503-assgn1.cpp
│   └── sum
├── MS-2503-assgn2/
│   ├── README.md
│   ├── MS-2503-assgn2.cpp
│   └── sim
├── MS-2503-assgn3/
│   ├── README.md
│   ├── MS-2503-assgn3.cpp
│   ├── input.txt
│   ├── output.txt
│   ├── expected_output.txt
│   └── mul
├── MS-2503-assgn4/
│   ├── README.md
│   ├── MS-2503-assgn4.cpp
│   ├── input.txt
│   ├── output.txt
│   ├── expected_output.txt
│   └── quick
├── MS-2503-assgn5/
│   ├── README.md
│   ├── MS-2503-assgn5.cpp
│   ├── MS-2503-assgn2.cpp
│   ├── input.txt
│   ├── output.txt
│   ├── expected_output.txt
│   └── MS-2503-assgn5
└── MS-2503-assgn6/
    ├── README.md
    ├── MS-2503-assgn6.cpp
    ├── input.txt
    ├── output.txt
    └── cannon
```

The executable files shown above already exist in the project. Their build settings and portability are not recorded; the README compilation examples use new executable names rather than overwriting them.

## Prerequisites

### Common

- A C++ compiler with an MPI compiler wrapper such as `mpic++`.
- An MPI development installation (headers and libraries) and runtime launcher such as `mpirun`.
- A terminal. Run each file-based program from its own assignment directory because the source uses fixed relative filenames such as `input.txt` and `output.txt`.

For Ubuntu, one common Open MPI setup is:

```bash
sudo apt update
sudo apt install build-essential openmpi-bin libopenmpi-dev
```

This is installation guidance, not confirmation of the MPI distribution originally used for these files.

### Assignment-specific execution constraints

| Assignment | Important constraint |
|---|---|
| 1 | Requires an even number of MPI processes; input `N` is entered at the terminal. |
| 2 | Requires an even number of MPI processes; interval counts and function are fixed in the source. |
| 3 | No process-count restriction is checked; reads `input.txt`. |
| 4 | Requires an even number of MPI processes; reads `input.txt`. |
| 5 | Requires process count `p < n`; reads an augmented matrix from `input.txt`. |
| 6 | Requires square process count `p`, `p < n`, and `n` divisible by `sqrt(p)`; reads two matrices from `input.txt`. |

## How to use this repository

1. Obtain or clone the repository after it is published.
2. Open the main project folder.
3. Choose an assignment folder and read its `README.md`.
4. Install the common MPI/C++ dependencies and follow that assignment’s specific constraints.
5. Compile from inside the assignment directory.
6. Run with a valid process count and, where required, the supplied input file.
7. Read the terminal output or inspect the generated `output.txt`.

For example, assignment 3 can be built and run as follows:

```bash
cd MS-2503-assgn3
mpic++ -std=c++11 MS-2503-assgn3.cpp -o matrix_vector_mpi
mpirun -np 4 ./matrix_vector_mpi
```

Compilation and process-count requirements differ by assignment. Refer to the assignment-specific README before running another program.

## Learning outcomes

Across the project, the implementations provide practice with:

- MPI initialization, ranks, communicators, and process counts.
- Work decomposition over sequence elements, integration points, rows, and matrix blocks.
- Broadcast, variable scatter/gather, reduction, point-to-point exchange, and Cartesian neighbor communication.
- Parallel numerical methods and matrix algorithms.
- Pivot coordination and elimination in a dependent computation.
- Complexity and communication trade-offs, including root-side bottlenecks.
- Compiling and launching MPI-enabled C++ programs from a terminal.

These are capabilities exercised by the source; the repository does not include timing results or benchmark claims.

## Author

**Vedant Pandurang Divate**  
M.Sc. Scientific Computing & Modeling & Simulation  

