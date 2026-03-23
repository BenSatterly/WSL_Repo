//
// Starting code for the portfolio exercise. Some required routines are included in a separate
// file (ending '_extra.h'); this file should not be altered, as it will be replaced with a different
// version for assessment.
//
// Compile as normal, e.g.,
//
// > gcc -o portfolioExercise portfolioExercise.c
//
// and launch with the problem size N and number of threads p as command line arguments, e.g.,
//
// > ./portfolioExercise 12 4
//


//
// Includes.
//
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <pthread.h>

#include "portfolioExercise_extra.h"        // Contains routines not essential to the assessment.




typedef struct { // Define structure used to pass data to each thread
    int start;
    int end;
    int N;
    float **M;
    float *u;
    float *v;
    float *dotProduct;
    pthread_mutex_t *mutex;
} ThreadData;

// Function each thread executes in runtime
void* worker(void* arg) {
    ThreadData* data = (ThreadData*)arg; //Cast a pointer to ThreadData structure

    float localDot = 0.0f; // Initialise a float for partial sum locally

    // Matrix-vector multiplication (Mu = v)
    for (int row = data -> start; row < data -> end; row++) { //Loop over assigned rows
        data->v[row] = 0.0f; //Initialise result for the row
        for (int col = 0; col < data -> N; col++) {
            data->v[row] += data->M[row][col] * data->u[col]; //Multiply for each column and sum
        }
    }

    // Partial dot product (i.e. v . v)
    for (int i = data -> start; i < data -> end; i++) {
        localDot += data->v[i] * data->v[i];
    }

    // Combine safely using mutexes
    pthread_mutex_lock(data->mutex); //Lock before writing to shared memory
    *(data->dotProduct) += localDot;
    pthread_mutex_unlock(data->mutex); // Unlock so other threads can write to it

    return NULL;

}

//
// Main.
//

int main( int argc, char **argv )
{
    //
    // Initialisation and set-up.
    //

    // Get problem size and number of threads from command line arguments.
    int N, nThreads;
    if( parseCmdLineArgs(argc,argv,&N,&nThreads)==-1 ) return EXIT_FAILURE;

    // Initialise (i.e, allocate memory and assign values to) the matrix and the vectors.
    float **M, *u, *v;
    if( initialiseMatrixAndVector(N,&M,&u,&v)==-1 ) return EXIT_FAILURE;

    // For debugging purposes; only display small problems (e.g., N=8 and nThreads=2 or 4).
    if( N<=12 ) displayProblem( N, M, u, v );

    // Start the timing now.
    struct timespec startTime, endTime;
    clock_gettime( CLOCK_REALTIME, &startTime );

    //
    // Parallel operations, timed.
    //
    float dotProduct = 0.0f;        // You should leave the result of your calculation in this variable.

    // Step 1. Matrix-vector multiplication Mu = v.

    pthread_t threads[nThreads]; // Array to store tID (thread IDs)
    ThreadData threadData[nThreads];
    pthread_mutex_t mutex; // Mutex for locking, for updating shared memory

    pthread_mutex_init(&mutex, NULL); // Define mutex

    int chunk = N / nThreads; // Number of rows per thread (i.e. the work pool)

    for (int i = 0; i < nThreads; i++) {
        threadData[i].start = i * chunk; // Index of row for thread to start on
        threadData[i].end = (i == nThreads - 1) ? N : (i + 1) * chunk; // Assign any leftover rows to last thread

        threadData[i].N = N; //Pass relevent values to thread, used for thE calculations
        threadData[i].M = M;
        threadData[i].u = u;
        threadData[i].v = v;
        threadData[i].dotProduct = &dotProduct;
        threadData[i].mutex = &mutex;

        pthread_create(&threads[i], NULL, worker, &threadData[i]); //Create the thread and begin executing
    }

    for (int i = 0; i < nThreads; i++) {
        pthread_join(threads[i], NULL); // When each thread finishes, join
    }

    pthread_mutex_destroy(&mutex); // DEstory the mutex after use

    // After completing Step 1, you can uncomment the following line to display M, u and v, to check your solution so far.
    if( N<=12 ) displayProblem( N, M, u, v );

    // Step 2. The dot product of the vector v with itself.

    // DO NOT REMOVE OR MODIFY THIS PRINT STATEMENT AS IT IS REQUIRED BY THE ASSESSMENT.
    printf( "Result of parallel calculation: %f\n", dotProduct );

    //
    // Check against the serial calculation.
    //

    // Output final time taken.
    clock_gettime( CLOCK_REALTIME, &endTime );
    double seconds = (double)( endTime.tv_sec + 1e-9*endTime.tv_nsec - startTime.tv_sec - 1e-9*startTime.tv_nsec );
    printf( "Time for parallel calculations: %g secs.\n", seconds );

    // Step 1. Matrix-vector multiplication Mu = v.
    for( int row=0; row<N; row++ )
    {
        v[row] = 0.0f;              // Make sure the right-hand side vector is initially zero.

        for( int col=0; col<N; col++ )
            v[row] += M[row][col] * u[col];
    }

    // Step 2: The dot product of the vector v with itself
    float dotProduct_serial = 0.0f;
    for( int i=0; i<N; i++ ) dotProduct_serial += v[i]*v[i];

    // DO NOT REMOVE OR MODIFY THIS PRINT STATEMENT AS IT IS REQUIRED BY THE ASSESSMENT.
    printf( "Result of the serial calculation: %f\n", dotProduct_serial );

    //
    // Clear up and quit.
    //
    freeMatrixAndVector( N, M, u, v );

    return EXIT_SUCCESS;
}