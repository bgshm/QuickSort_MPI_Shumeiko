#include <iostream>
#include <vector>
#include <mpi.h>
#include <algorithm>
#include <cstdlib>

using namespace std;

void quickSortSequential(vector<int>& arr, int left, int right) {
    if (left < right) {
        int pivot = arr[right];
        int i = left - 1;
        for (int j = left; j < right; j++) {
            if (arr[j] <= pivot) {
                i++;
                swap(arr[i], arr[j]);
            }
        }
        swap(arr[i + 1], arr[right]);
        int partitionIndex = i + 1;

        quickSortSequential(arr, left, partitionIndex - 1);
        quickSortSequential(arr, partitionIndex + 1, right);
    }
}

vector<int> mergeArrays(const vector<int>& left, const vector<int>& right) {
    vector<int> result(left.size() + right.size());
    merge(left.begin(), left.end(), right.begin(), right.end(), result.begin());
    return result;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int procNum, procRank;
    MPI_Comm_size(MPI_COMM_WORLD, &procNum);
    MPI_Comm_rank(MPI_COMM_WORLD, &procRank);

    int n = 50000000;
    int local_n = n / procNum;

    vector<int> arr;
    vector<int> local_arr(local_n);
    double startSeq = 0, endSeq = 0;

    if (procRank == 0) {
        arr.resize(n);
        for (int i = 0; i < n; i++) arr[i] = rand() % n;

        vector<int> arrSeq = arr;
        startSeq = MPI_Wtime();
        quickSortSequential(arrSeq, 0, n - 1);
        endSeq = MPI_Wtime();

        cout << "MPI QuickSort\n";
        cout << "Sequential Time: " << endSeq - startSeq << " seconds\n";
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double startPar = MPI_Wtime();

    MPI_Scatter(arr.data(), local_n, MPI_INT, local_arr.data(), local_n, MPI_INT, 0, MPI_COMM_WORLD);
    quickSortSequential(local_arr, 0, local_n - 1);

    vector<int> gathered_arr;
    if (procRank == 0) gathered_arr.resize(n);

    MPI_Gather(local_arr.data(), local_n, MPI_INT, gathered_arr.data(), local_n, MPI_INT, 0, MPI_COMM_WORLD);

    if (procRank == 0) {
        vector<int> final_result;
        for (int i = 0; i < procNum; i++) {
            vector<int> chunk(gathered_arr.begin() + i * local_n, gathered_arr.begin() + (i + 1) * local_n);
            if (i == 0) final_result = chunk;
            else final_result = mergeArrays(final_result, chunk);
        }

        double endPar = MPI_Wtime();
        cout << "Parallel Time:   " << endPar - startPar << " seconds\n";
        cout << "Speedup:         " << (endSeq - startSeq) / (endPar - startPar) << "\n";
    }

    MPI_Finalize();
    return 0;
}