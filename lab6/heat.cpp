#include <iostream>
#include <fstream>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <string>
#include <boost/program_options.hpp>

namespace po = boost::program_options;

// Corner values: top-left=10, top-right=20, bottom-right=30, bottom-left=20
static const double TL = 10.0, TR = 20.0, BR = 30.0, BL = 20.0;

static void init_grid(double* A, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            A[i * n + j] = 0.0;

    // Linear interpolation on boundaries
    for (int j = 0; j < n; j++) {
        A[0 * n + j]     = TL + (TR - TL) * j / (n - 1);  // top row
        A[(n-1) * n + j] = BL + (BR - BL) * j / (n - 1);  // bottom row
    }
    for (int i = 0; i < n; i++) {
        A[i * n + 0]       = TL + (BL - TL) * i / (n - 1);  // left col
        A[i * n + (n - 1)] = TR + (BR - TR) * i / (n - 1);  // right col
    }
}

static void print_grid(const double* A, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            std::cout << std::setw(9) << std::fixed << std::setprecision(4) << A[i * n + j];
        std::cout << "\n";
    }
}

static void save_grid(const double* A, int n) {
    std::string fname = "result_" + std::to_string(n) + ".txt";
    std::ofstream out(fname);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            out << std::scientific << std::setprecision(6) << A[i * n + j] << " ";
        out << "\n";
    }
    std::cout << "Result saved to " << fname << "\n";
}

int main(int argc, char* argv[]) {
    int    n, max_iter, check_interval;
    double eps;

    po::options_description desc("Heat equation solver (OpenACC, 5-point Jacobi stencil)");
    desc.add_options()
        ("help,h",  "Print this help message")
        ("size,n",  po::value<int>(&n)->default_value(128),
                    "Grid size NxN (128, 256, 512, 1024)")
        ("eps,e",   po::value<double>(&eps)->default_value(1e-6),
                    "Convergence tolerance")
        ("iter,i",  po::value<int>(&max_iter)->default_value(1000000),
                    "Maximum number of iterations")
        ("check,c", po::value<int>(&check_interval)->default_value(100),
                    "Error check interval (1=every iter, 100=every 100 iters)");

    po::variables_map vm;
    try {
        po::store(po::parse_command_line(argc, argv, desc), vm);
        po::notify(vm);
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n" << desc;
        return 1;
    }
    if (vm.count("help")) { std::cout << desc; return 0; }

    double* A    = new double[n * n]();
    double* Anew = new double[n * n]();

    init_grid(A,    n);
    init_grid(Anew, n);

    // Print initial small grids for verification
    if (n <= 13) {
        std::cout << "=== Initial grid " << n << "x" << n << " ===\n";
        print_grid(A, n);
    }

    double error = 1.0;
    int    iter  = 0;

    auto t0 = std::chrono::high_resolution_clock::now();

#pragma acc data copyin(A[0:n*n]) copyin(Anew[0:n*n])
    {
        while (iter < max_iter) {
            // Jacobi update: Anew = 0.25*(A[i-1][j]+A[i+1][j]+A[i][j-1]+A[i][j+1])
#pragma acc parallel loop gang present(A[0:n*n], Anew[0:n*n])
            for (int i = 1; i < n - 1; i++) {
#pragma acc loop vector
                for (int j = 1; j < n - 1; j++) {
                    Anew[i*n+j] = 0.25 * (A[(i-1)*n+j] + A[(i+1)*n+j] +
                                           A[i*n+(j-1)] + A[i*n+(j+1)]);
                }
            }

            // Periodically compute convergence error (separate kernel, no seq constraint)
            if ((iter % check_interval) == 0) {
                error = 0.0;
#pragma acc parallel loop gang reduction(max:error) present(A[0:n*n], Anew[0:n*n])
                for (int i = 1; i < n - 1; i++) {
#pragma acc loop vector reduction(max:error)
                    for (int j = 1; j < n - 1; j++) {
                        double d = std::fabs(Anew[i*n+j] - A[i*n+j]);
                        if (d > error) error = d;
                    }
                }
            }

            // Copy Anew -> A (boundaries stay fixed)
#pragma acc parallel loop gang present(A[0:n*n], Anew[0:n*n])
            for (int i = 1; i < n - 1; i++) {
#pragma acc loop vector
                for (int j = 1; j < n - 1; j++)
                    A[i*n+j] = Anew[i*n+j];
            }

            iter++;
            if (error < eps) break;
        }
#pragma acc update self(A[0:n*n])
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "Iterations: " << iter << "\n"
              << "Error:      " << std::scientific << std::setprecision(6) << error << "\n"
              << "Time:       " << std::fixed << std::setprecision(3) << elapsed << " s\n";

    // Print result for small grids (task requirement: 10x10 and 13x13)
    if (n <= 13) {
        std::cout << "=== Result grid " << n << "x" << n << " ===\n";
        print_grid(A, n);
    }

    save_grid(A, n);

    delete[] A;
    delete[] Anew;
    return 0;
}
