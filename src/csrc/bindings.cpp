#include <pybind11/pybind11.h>
#include <pybind11/stl.h> // Crucial: Auto-converts C++ std::vector/tuple to Python lists/tuples
#include <vector>
#include <tuple>
#include <string>

namespace py = pybind11;

// Forward declaration
std::vector<std::tuple<int, int, float>> process_csv_cpu(std::string filepath, int num_threads);

PYBIND11_MODULE(finaccess_data, m) {
    m.doc() = "Titan CPU Data Orchestrator - Fast CSV Parsing";
    
    m.def("process_csv", &process_csv_cpu, 
          "Parse a CSV file using true C++ multithreading bypassing the GIL",
          py::arg("filepath"), py::arg("num_threads") = 4);
}
