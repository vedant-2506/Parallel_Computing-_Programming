#include<iostream>
#include<mpi.h>
#include<vector>
#include<fstream>
using namespace std;

int main(int argc,char * argv[])
{

    MPI_Init(&argc,&argv);

    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

    int m = 0;
    int n = 0;

    vector<int> matrix_A;
    vector<int> vector_B;

    //read input file
    if(rank==0)
    {
        ifstream fin("input.txt");

        if(!fin)
        {
            cout<<"Unable to open input.txt"<<endl;
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        fin>>n>>m;

        if(!fin || n<=0 || m<=0)
        {
            cout<<"Invalid matrix dimensions"<<endl;
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        matrix_A.resize(n*m);
        vector_B.resize(m);

        for(int i=0; i<n*m; i++)
        {
            if(!(fin>>matrix_A[i]))
            {
                cout<<"Invalid matrix data"<<endl;
                MPI_Abort(MPI_COMM_WORLD,1);
            }
        }

        for(int i=0; i<m; i++)
        {
            if(!(fin>>vector_B[i]))
            {
                cout<<"Invalid vector data"<<endl;
                MPI_Abort(MPI_COMM_WORLD,1);
            }
        }

        fin.close();
    }

    //send matrix dimensions to all processors
    MPI_Bcast(&n,1,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Bcast(&m,1,MPI_INT,0,MPI_COMM_WORLD);

    //send vector to all processors
    if(rank!=0)
    {
        vector_B.resize(m);
    }

    MPI_Bcast(vector_B.data(),m,MPI_INT,0,MPI_COMM_WORLD);

    //divide matrix rows among processors
    int base = n / size;
    int rem = n % size;

    int part = base + (rank < rem ? 1 : 0);

    vector<int> sendcounts(size);
    vector<int> displs(size);

    int offset = 0;

    for(int i=0; i<size; i++)
    {
        int rows = base + (i < rem ? 1 : 0);
        sendcounts[i] = rows*m;
        displs[i] = offset;
        offset += sendcounts[i];
    }

    vector<int> local_A(part*m);

    MPI_Scatterv(matrix_A.data(),sendcounts.data(),displs.data(), MPI_INT,local_A.data(),part*m,MPI_INT, 0,MPI_COMM_WORLD);

    //multiplication
    vector<int> local_x(part,0);

    for(int i=0; i<part; i++)
    {
        for(int j=0; j<m; j++)
        {
            local_x[i] += local_A[i*m+j]*vector_B[j];
        }
    }

    //gather final result
    vector<int> y;

    if(rank==0)
    {
        y.resize(n);
    }

    vector<int> result_counts(size);
    vector<int> result_displs(size);

    offset = 0;

    for(int i=0; i<size; i++)
    {
        int rows = base + (i < rem ? 1 : 0);
        result_counts[i] = rows;
        result_displs[i] = offset;
        offset += rows;
    }

    MPI_Gatherv(local_x.data(),part,MPI_INT,
                y.data(),result_counts.data(),
                result_displs.data(),MPI_INT,
                0,MPI_COMM_WORLD);

    //store output in file
    if(rank==0)
    {
        ofstream fout("output.txt");

        if(!fout)
        {
            cout<<"Unable to create output.txt"<<endl;
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        fout<<"Result of Matrix-Vector Multiplication"<<endl;

        for(int i=0; i<n; i++)
        {
            fout<<y[i]<<endl;
        }

        fout.close();

        cout<<"Result stored in output.txt"<<endl;
    }

    MPI_Finalize();
    return 0;
}
