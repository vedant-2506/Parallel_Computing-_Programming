#include<iostream>
#include<mpi.h>
#include<vector>
#include<iomanip>
#include<cmath>
#include<fstream>
#include<algorithm>

using namespace std;

int main(int argc , char* argv[])
{

    MPI_Init(&argc , &argv);  //init mpi envirnment
    int rank ,size;
    MPI_Comm_rank(MPI_COMM_WORLD , &rank);    //handel the rank
    MPI_Comm_size(MPI_COMM_WORLD , &size);   //handel the size

    int n=0;
    vector<double>A;

    //read input file on rank 0
    if(rank == 0)
    {
        ifstream fin("input.txt");

        if(!fin)
        {
            cout<<"Unable to open input.txt"<<endl;
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        fin>>n;

        if(!fin || n<=size)
        {
            cout<<"Invalid matrix size. Required condition is p < n."<<endl;
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        A.resize(n*(n+1));

        for(int i=0; i<n*(n+1); i++)
        {
            if(!(fin>>A[i]))
            {
                cout<<"Invalid matrix data in input.txt"<<endl;
                MPI_Abort(MPI_COMM_WORLD,1);
            }
        }

        fin.close();

        //Original matrix
        cout<<"Original Matrix is "<<endl;
        for(int i=0; i<n; i++)
        {
            for(int j=0; j<n+1; j++)
            {
                cout<<setw(10)<<A[i*(n+1)+j]<<" ";
            }
            cout<<endl;
        }
    }

    MPI_Bcast(&n,1,MPI_INT,0,MPI_COMM_WORLD);

    if(size>=n)
    {
        if(rank==0)
        {
            cout<<"Number of processors must be less than n."<<endl;
        }
        MPI_Abort(MPI_COMM_WORLD,1);
    }

    //1D row-wise partitioning
    int base = n/size;
    int rem = n%size;

    vector<int>sendcounts(size);
    vector<int>displs(size);
    vector<int>row_start(size);

    int offset=0;
    for(int i=0; i<size; i++)
    {
        int rows = base + (i<rem ? 1 : 0);
        sendcounts[i] = rows*(n+1);
        displs[i] = offset;
        row_start[i] = offset/(n+1);
        offset += sendcounts[i];
    }

    int local_rows = base + (rank<rem ? 1 : 0);
    int first_row = row_start[rank];

    vector<double>A_local(local_rows*(n+1));

    MPI_Scatterv(A.data(),sendcounts.data(),displs.data(),MPI_DOUBLE, A_local.data(),local_rows*(n+1),MPI_DOUBLE, 0,MPI_COMM_WORLD);

    vector<double>pivot_row(n+1);

    //Gaussian Elimination with partial pivoting
    for(int k=0; k<n-1; k++)
    {
        double local_max = -1.0;
        int local_pivot = -1;

        //find local maximum in pivot column
        for(int i=0; i<local_rows; i++)
        {
            int global_row = first_row+i;

            if(global_row>=k)
            {
                double value = abs(A_local[i*(n+1)+k]);

                if(value>local_max)
                {
                    local_max = value;
                    local_pivot = global_row;
                }
            }
        }

        //find global pivot row
        struct
        {
            double value;
            int index;
        } local_pair, global_pair;

        local_pair.value = local_max;
        local_pair.index = (local_pivot==-1 ? n : local_pivot);

        MPI_Allreduce(&local_pair,&global_pair,1,MPI_DOUBLE_INT,  MPI_MAXLOC,MPI_COMM_WORLD);

        int pivot_index = global_pair.index;

        if(global_pair.value<1e-12 || pivot_index==n)
        {
            if(rank==0)
            {
                cout<<"The system has no unique solution (singular matrix)."<<endl;
            }
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        //find owners of current row and pivot row
        int owner_k=0;
        int owner_pivot=0;

        for(int i=0; i<size; i++)
        {
            int rows = base + (i<rem ? 1 : 0);

            if(k>=row_start[i] && k<row_start[i]+rows)
            {
                owner_k=i;
            }

            if(pivot_index>=row_start[i] && pivot_index<row_start[i]+rows)
            {
                owner_pivot=i;
            }
        }

        //swap rows when required
        if(owner_k==owner_pivot)
        {
            if(rank==owner_k)
            {
                int row1 = (k-first_row)*(n+1);
                int row2 = (pivot_index-first_row)*(n+1);

                for(int j=0; j<n+1; j++)
                {
                    swap(A_local[row1+j],A_local[row2+j]);
                }
            }
        }
        else
        {
            if(rank==owner_k)
            {
                int row_pos = (k-first_row)*(n+1);

                MPI_Sendrecv(&A_local[row_pos],n+1,MPI_DOUBLE,owner_pivot,0,
                             pivot_row.data(),n+1,MPI_DOUBLE,owner_pivot,0, MPI_COMM_WORLD,MPI_STATUS_IGNORE);

                for(int j=0; j<n+1; j++)
                {
                    A_local[row_pos+j] = pivot_row[j];
                }
            }
            else if(rank==owner_pivot)
            {
                int row_pos = (pivot_index-first_row)*(n+1);

                MPI_Sendrecv(&A_local[row_pos],n+1,MPI_DOUBLE,owner_k,0,
                             pivot_row.data(),n+1,MPI_DOUBLE,owner_k,0,
                             MPI_COMM_WORLD,MPI_STATUS_IGNORE);

                for(int j=0; j<n+1; j++)
                {
                    A_local[row_pos+j] = pivot_row[j];
                }
            }
        }

        //broadcast pivot row
        if(rank==owner_k)
        {
            int row_pos = (k-first_row)*(n+1);

            for(int j=0; j<n+1; j++)
            {
                pivot_row[j] = A_local[row_pos+j];
            }
        }

        MPI_Bcast(pivot_row.data(),n+1,MPI_DOUBLE,owner_k,MPI_COMM_WORLD);

        //eliminate rows below pivot row
        for(int i=0; i<local_rows; i++)
        {
            int global_row = first_row+i;

            if(global_row>k)
            {
                double factor = A_local[i*(n+1)+k]/pivot_row[k];

                A_local[i*(n+1)+k] = 0;

                for(int j=k+1; j<n+1; j++)
                {
                    A_local[i*(n+1)+j] -= factor*pivot_row[j];
                }
            }
        }
    }

    //gather upper triangular matrix on rank 0
    if(rank==0)
    {
        A.resize(n*(n+1));
    }

    MPI_Gatherv(A_local.data(),local_rows*(n+1),MPI_DOUBLE, A.data(),sendcounts.data(),displs.data(),MPI_DOUBLE, 0,MPI_COMM_WORLD);

    //back substitution and output
    if(rank==0)
    {
        vector<double>x(n,0);

        if(abs(A[(n-1)*(n+1)+(n-1)])<1e-12)
        {
            cout<<"The system has no unique solution."<<endl;
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        for(int i=n-1; i>=0; i--)
        {
            double sum = A[i*(n+1)+n];

            for(int j=i+1; j<n; j++)
            {
                sum -= A[i*(n+1)+j]*x[j];
            }

            x[i] = sum/A[i*(n+1)+i];
        }

        cout<<fixed<<setprecision(4);

        cout<<"Upper Triangular Matrix is "<<endl;
        for(int i=0; i<n; i++)
        {
            for(int j=0; j<n+1; j++)
            {
                double value = A[i*(n+1)+j];

                if(abs(value)<1e-9)
                {
                    value=0;
                }

                cout<<setw(10)<<value<<" ";
            }
            cout<<endl;
        }

        cout<<"Solution is "<<endl;
        for(int i=0; i<n; i++)
        {
            cout<<"x"<<i+1<<" = "<<x[i]<<endl;
        }

        ofstream fout("output.txt");

        if(!fout)
        {
            cout<<"Unable to create output.txt"<<endl;
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        fout<<fixed<<setprecision(6);
        fout<<"Upper Triangular Matrix:"<<endl;

        for(int i=0; i<n; i++)
        {
            for(int j=0; j<n+1; j++)
            {
                double value = A[i*(n+1)+j];

                if(abs(value)<1e-9)
                {
                    value=0;
                }

                fout<<setw(12)<<value<<" ";
            }
            fout<<endl;
        }

        fout<<endl<<"Solution:"<<endl;
        for(int i=0; i<n; i++)
        {
            fout<<"x"<<i+1<<" = "<<x[i]<<endl;
        }

        fout.close();
        cout<<"Output stored in output.txt"<<endl;
    }

    MPI_Finalize(); //break enivornment
    return 0;
}
