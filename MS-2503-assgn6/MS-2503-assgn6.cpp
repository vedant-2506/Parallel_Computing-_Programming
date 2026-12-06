#include <mpi.h>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

using namespace std;

bool isPerfectSquare(int value, int &root) {
    root = static_cast<int>(sqrt(static_cast<double>(value)));

    while ((root + 1) * (root + 1) <= value) ++root;

    while (root * root > value) --root;

    return root * root == value;
}

int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);

    int worldRank, processCount;

    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);

    // Fixed input and output filenames
    const char* inputFile = "input.txt";
    const char* outputFile = "output.txt";

    int n = 0, gridSize = 0, valid = 1;

    vector<long long> matrixA, matrixB;

    // Rank 0 reads the input file
    if (worldRank == 0) {
        ifstream input(inputFile);

        if (!input) {
            cerr << "Error: cannot open input file: " << inputFile << '\n';
            valid = 0;
        }
        else {
            input >> n;

            if (!input || n <= 0) {
                cerr << "Error: matrix dimension must be positive.\n";
                valid = 0;
            }
            else {
                matrixA.resize(static_cast<size_t>(n) * n);
                matrixB.resize(static_cast<size_t>(n) * n);

                // Read Matrix A
                for (size_t i = 0; i < matrixA.size(); ++i) {

                    if (!(input >> matrixA[i])) {
                        valid = 0;
                        break;
                    }
                }

                if (!valid)
                    cerr << "Error: insufficient values for matrix A.\n";

                // Read Matrix B
                if (valid) {

                    for (size_t i = 0; i < matrixB.size(); ++i) {

                        if (!(input >> matrixB[i])) {
                            valid = 0;
                            break;
                        }
                    }

                    if (!valid)
                        cerr << "Error: insufficient values for matrix B.\n";
                }
            }
        }

        // Check whether process count is a perfect square
        if (valid && !isPerfectSquare(processCount, gridSize)) {
            cerr << "Error: process count must be a perfect square (1, 4, 9, ...).\n";
            valid = 0;
        }

        // Check assignment condition p < n
        if (valid && processCount >= n) {
            cerr << "Error: assignment requires p < n. Current p = "
                 << processCount << ", n = " << n << ".\n";
            valid = 0;
        }

        // Check divisibility of matrix dimension
        if (valid && n % gridSize != 0) {
            cerr << "Error: n must be divisible by sqrt(p).\n";
            valid = 0;
        }
    }

    // Broadcast validation result
    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (!valid) {
        MPI_Finalize();
        return 1;
    }

    // Broadcast matrix dimension and grid size
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&gridSize, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Create 2D periodic Cartesian topology
    int dimensions[2] = {gridSize, gridSize};
    int periods[2] = {1, 1};

    MPI_Comm Vedant;

    MPI_Cart_create(MPI_COMM_WORLD, 2, dimensions, periods, 0, &Vedant);

    int rank, coordinates[2];

    MPI_Comm_rank(Vedant, &rank);
    MPI_Cart_coords(Vedant, rank, 2, coordinates);

    int blockSize = n / gridSize;
    int elementsPerBlock = blockSize * blockSize;

    vector<long long> packedA, packedB;

    // Rank 0 divides matrices into blocks
    if (rank == 0) {

        packedA.resize(static_cast<size_t>(processCount) * elementsPerBlock);
        packedB.resize(static_cast<size_t>(processCount) * elementsPerBlock);

        for (int process = 0; process < processCount; ++process) {
            int coords[2];

            MPI_Cart_coords(Vedant, process, 2, coords);

            int rowStart = coords[0] * blockSize;
            int colStart = coords[1] * blockSize;

            for (int i = 0; i < blockSize; ++i) {
                for (int j = 0; j < blockSize; ++j) {
                    int sourceIndex = (rowStart + i) * n + colStart + j;

                    int blockIndex = process * elementsPerBlock + i * blockSize + j;

                    packedA[blockIndex] = matrixA[sourceIndex];
                    packedB[blockIndex] = matrixB[sourceIndex];
                }
            }
        }
    }

    // Local matrix blocks
    vector<long long> localA(elementsPerBlock);
    vector<long long> localB(elementsPerBlock);
    vector<long long> localC(elementsPerBlock, 0);

    // Scatter matrix A blocks
    MPI_Scatter(rank == 0 ? packedA.data() : nullptr, elementsPerBlock, MPI_LONG_LONG_INT, localA.data(), elementsPerBlock, MPI_LONG_LONG_INT, 0, Vedant);

    // Scatter matrix B blocks
    MPI_Scatter(rank == 0 ? packedB.data() : nullptr, elementsPerBlock, MPI_LONG_LONG_INT, localB.data(), elementsPerBlock, MPI_LONG_LONG_INT, 0, Vedant);

    int source, destination;

    // Initial skew:
    // A moves left by row coordinate
    // B moves up by column coordinate

    // Initial skew of Matrix A
    for (int shift = 0; shift < coordinates[0]; ++shift) {

        MPI_Cart_shift(Vedant, 1, -1, &source, &destination);

        MPI_Sendrecv_replace(localA.data(), elementsPerBlock, MPI_LONG_LONG_INT, destination, 20, source, 20, Vedant, MPI_STATUS_IGNORE);
    }

    // Initial skew of Matrix B
    for (int shift = 0; shift < coordinates[1]; ++shift) {

        MPI_Cart_shift(Vedant, 0, -1, &source, &destination);

        MPI_Sendrecv_replace(localB.data(), elementsPerBlock, MPI_LONG_LONG_INT, destination, 30, source, 30, Vedant, MPI_STATUS_IGNORE);
    }

    // Cannon's matrix multiplication stages
    for (int stage = 0; stage < gridSize; ++stage) {

        // Local block multiplication
        for (int i = 0; i < blockSize; ++i) {
            for (int j = 0; j < blockSize; ++j) {
                for (int k = 0; k < blockSize; ++k) {
                    localC[i * blockSize + j] += localA[i * blockSize + k] * localB[k * blockSize + j];
                }
            }
        }

        // Shift blocks for the next stage
        if (stage < gridSize - 1) {

            // Shift A left
            MPI_Cart_shift(Vedant, 1, -1, &source, &destination);

            MPI_Sendrecv_replace(localA.data(), elementsPerBlock, MPI_LONG_LONG_INT, destination, 40, source, 40, Vedant, MPI_STATUS_IGNORE);

            // Shift B upward
            MPI_Cart_shift(Vedant, 0, -1, &source, &destination);

            MPI_Sendrecv_replace(localB.data(), elementsPerBlock, MPI_LONG_LONG_INT, destination, 50, source, 50, Vedant, MPI_STATUS_IGNORE);
        }
    }

    // Gather calculated result blocks
    vector<long long> gathered;

    if (rank == 0) {
        gathered.resize(static_cast<size_t>(processCount) * elementsPerBlock);
    }

    MPI_Gather(localC.data(), elementsPerBlock, MPI_LONG_LONG_INT, rank == 0 ? gathered.data() : nullptr, elementsPerBlock, MPI_LONG_LONG_INT, 0, Vedant);

    // Rank 0 reconstructs the final matrix
    if (rank == 0) {
        vector<long long> result(static_cast<size_t>(n) * n, 0);

        for (int process = 0; process < processCount; ++process) {
            int coords[2];

            MPI_Cart_coords(Vedant, process, 2, coords);

            int rowStart = coords[0] * blockSize;
            int colStart = coords[1] * blockSize;

            for (int i = 0; i < blockSize; ++i) {
                for (int j = 0; j < blockSize; ++j) {

                    int blockIndex = process * elementsPerBlock + i * blockSize + j;

                    int resultIndex = (rowStart + i) * n + colStart + j;

                    result[resultIndex] = gathered[blockIndex];
                }
            }
        }

        // Write result to output file
        ofstream output(outputFile);

        if (!output) {
            cerr << "Error: cannot create output file: " << outputFile << '\n';
        }
        else {
            output << "Matrix product (A x B), dimension " << n << " x " << n << '\n';

            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    output << result[i * n + j];

                    if (j + 1 < n)
                        output << ' ';
                }

                output << '\n';
            }

            cout << "Cannon's matrix multiplication completed.\n";
            cout << "Processes used: " << processCount << " (" << gridSize << " x " << gridSize << " grid)\n";
            cout << "Result written to: " << outputFile << '\n';
        }
    }

    MPI_Comm_free(&Vedant);

    MPI_Finalize();

    return 0;
}
