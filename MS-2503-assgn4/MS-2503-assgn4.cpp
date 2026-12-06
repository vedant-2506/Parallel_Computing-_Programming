#include<iostream>
#include<mpi.h>
#include<vector>
#include<fstream>
using namespace std;

void swap(double &a , double &b)
{
    double temp = a;
    a = b;
    b = temp;
}

int partition(vector<double>& arr,int start,int end)
{
    double pivot = arr[end];
    int i=start-1;

    for(int j=start;j<end;j++)
    {
        if(arr[j]<=pivot)
        {
            i++;
            swap(arr[i],arr[j]);
        }
    }

    swap(arr[i+1],arr[end]);
    return i+1;
}

void QusickSort(vector<double>& arr,int start,int end)
{
    if(start<end)
    {
        int pivot=partition(arr,start,end);
        QusickSort(arr,start,pivot-1);
        QusickSort(arr,pivot+1,end);
    }
}

int main(int argc,char * argv[])
{
    MPI_Init(&argc,&argv);

    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

    //allow only even processors
    if(size%2 != 0)
    {
        if(rank==0)
        {
            cout<<"Error: Use an even number of processors."<<endl;
        }

        MPI_Finalize();
        return 0;
    }

    int n = 0;
    vector<double>arr;

    //read input file
    if(rank==0)
    {
        ifstream fin("input.txt");

        if(!fin)
        {
            cout<<"Unable to open input.txt"<<endl;
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        fin>>n;

        if(!fin || n<=0)
        {
            cout<<"Invalid number of elements in input.txt"<<endl;
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        arr.resize(n);

        for(int i=0;i<n;i++)
        {
            if(!(fin>>arr[i]))
            {
                cout<<"Invalid input data"<<endl;
                MPI_Abort(MPI_COMM_WORLD,1);
            }
        }

        fin.close();
    }

    //send number of elements to all processors
    MPI_Bcast(&n,1,MPI_INT,0,MPI_COMM_WORLD);

    //divide elements among processors
    int base = n/size;
    int rem = n%size;

    vector<int> sendcounts(size);
    vector<int> displs(size);

    int offset = 0;

    for(int i=0;i<size;i++)
    {
        int part = base + (i<rem ? 1 : 0);
        sendcounts[i] = part;
        displs[i] = offset;
        offset += part;
    }

    int count = base + (rank<rem ? 1 : 0);
    vector<double>local_arr(count);

    //scatter data
    MPI_Scatterv(arr.data(),sendcounts.data(),displs.data() ,MPI_DOUBLE,local_arr.data(),count , MPI_DOUBLE,0,MPI_COMM_WORLD);

    //local quick sort
    QusickSort(local_arr,0,count-1);

    //gather sorted parts
    vector<double> result;

    if(rank==0)
    {
        result.resize(n);
    }

    MPI_Gatherv(local_arr.data(),count,MPI_DOUBLE, result.data(),sendcounts.data(),displs.data(), MPI_DOUBLE,0,MPI_COMM_WORLD);

    if(rank==0)
    {
        //final quick sort
        QusickSort(result,0,n-1);

        //store sorted output in file
        ofstream fout("output.txt");

        if(!fout)
        {
            cout<<"Unable to create output.txt"<<endl;
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        fout<<"Sorted numbers:"<<endl;

        for(int i=0;i<n;i++)
        {
            fout<<result[i]<<endl;
        }

        fout.close();

        cout<<"Sorted output stored in output.txt"<<endl;
    }

    MPI_Finalize();
    return 0;
}