#include<iostream>
#include<mpi.h>
#include<vector>
#include<cmath>
using namespace std;

//function
double function(double x)
{
    return x*x*exp(-x);
}


int main(int argc , char* argv[])
{

    MPI_Init(&argc , &argv);  //init mpi environment

    int rank ,size;
    MPI_Comm_rank(MPI_COMM_WORLD , &rank);    //handle the rank
    MPI_Comm_size(MPI_COMM_WORLD , &size);   //handle the size

    double a=0 , b=4;
    int intervals[3] = {16,24,36};

    //rank0
    for(int k=0; k<3; k++)
    {
        int n = intervals[k];

        //check Simpson's 3/8 rule condition
        if(n%3 != 0)
        {
            if(rank == 0)
            {
                cout<<"For N = "<<n<<endl;
                cout<<"Simpson's 3/8 rule is not applicable."<<endl;
                cout<<"Number of intervals must be divisible by 3."<<endl;
                cout<<endl;
            }

            continue;
        }

        double h = (b-a)/n;

        int base = (n-1)/size;
        int rem = (n-1)%size;

        //divide interior points among even and odd processors
        int part = base + (rank < rem ? 1 : 0);

        int start = 1 + (rank*base) + (rank < rem ? rank : rem);
        int end = start + part - 1;

        //local sum
        double local_sum=0;

        for(int i=start; i<=end; i++)
        {
            double x = a+(i*h);
            double y = function(x);

            if(i%3 == 0)
            {
                local_sum += 2*y;
            }
            else
            {
                local_sum += 3*y;
            }
        }

        //global sum
        double global_sum=0;

        MPI_Reduce(&local_sum, &global_sum, 1, MPI_DOUBLE,  MPI_SUM, 0, MPI_COMM_WORLD);

        //display processor-wise distribution
        cout<<"Rank "<<rank<<" | N = "<<n
            <<" | Start = "<<start
            <<" | End = "<<end
            <<" | Points = "<<part<<endl;

        if(rank == 0)
        {
            double f_a = function(a);
            double f_b = function(b);

            global_sum += f_a + f_b;

            double sim = ((3*h)/8) * global_sum;

            cout<<"For N = "<<n<<endl;
            cout<<"Simpson 3/8 = "<<sim<<endl;
            cout<<endl;
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    MPI_Finalize(); //end environment
    return 0;
}
