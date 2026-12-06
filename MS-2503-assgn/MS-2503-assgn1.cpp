#include<iostream>
#include<mpi.h>
#include<vector>
using namespace std;

int main(int argc, char* argv[]){

    //MPI setup
    MPI_Init(&argc, &argv);  //init mpi environment

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);    //handle the rank
    MPI_Comm_size(MPI_COMM_WORLD, &size);   //handle the size

    //allow only even number of processors
    if(size%2 != 0){
        if(rank == 0){
            cout << "Error: Use an even number of processors." << endl;
        }

        MPI_Finalize();
        return 0;
    }

    //user input
    int n = 0;
    if(rank == 0){
        cout << "Find the sum of N natural numbers." << endl;
        cout << "Enter only Positive Number : ";
        cin >> n;

        if(n <= 0){
            cout << "Error: Enter a positive number." << endl;
        }
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if(n <= 0){
        MPI_Finalize();
        return 0;
    }

    //create array to store numbers
    vector<int> A(n);

    int part = n / size;
    int rem = n % size;

    vector<int> counts(size);
    vector<int> displs(size);

    int offset = 0;

    for(int i = 0; i < size; i++){
        counts[i] = part + (i < rem ? 1 : 0);
        displs[i] = offset;
        offset += counts[i];
    }

    vector<int> local_A(counts[rank]);

    //0th rank
    if(rank == 0){

        //store data
        for(int i = 0; i < n; i++){
            A[i] = i + 1;
        }

    }

    //send data
    MPI_Scatterv(A.data(), counts.data(), displs.data(), MPI_INT, local_A.data(), counts[rank], MPI_INT, 0, MPI_COMM_WORLD);
    
    
    //local sum
    int local_sum = 0;

    for(int i = 0; i < counts[rank]; i++){
        local_sum += local_A[i];
    }

    cout << "On processor " << rank << " sum is "
         << local_sum << endl;

    //global sum
    int global_sum = 0;

    MPI_Reduce(&local_sum, &global_sum, 1, MPI_INT,
               MPI_SUM, 0, MPI_COMM_WORLD);

    if(rank == 0){
        cout << "Sum of " << n
             << " natural numbers is " << global_sum << endl;
    }

    MPI_Finalize(); //break environment
    return 0;
}