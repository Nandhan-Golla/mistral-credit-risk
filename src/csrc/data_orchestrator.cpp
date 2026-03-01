#include <iostream>
#include <vector>
#include <string>
#include <thread>
#include <mutex>
#include <tuple>
#include <fstream>
#include <sstream>

std::mutex data_mutex;

// Worker Node: Parses a specific chunk of the CSV lines concurrently
void parse_chunk(const std::vector<std::string>& lines, int start_idx, int end_idx, std::vector<std::tuple<int, int, float>>& global_edges) {
    std::vector<std::tuple<int, int, float>> local_edges;
    
    for (int i = start_idx; i < end_idx; ++i) {
        if (lines[i].empty()) continue;
        
        std::stringstream ss(lines[i]);
        std::string item;
        int source, target;
        float weight;

        try {
            std::getline(ss, item, ','); source = std::stoi(item);
            std::getline(ss, item, ','); target = std::stoi(item);
            std::getline(ss, item, ','); weight = std::stof(item);
            
            local_edges.push_back(std::make_tuple(source, target, weight));
        } catch (...) {
            // If a row is corrupted, we silently drop it and keep moving at max speed.
            continue;
        }
    }

    // Lock the global vector just long enough to dump the local thread's payload
    std::lock_guard<std::mutex> lock(data_mutex);
    global_edges.insert(global_edges.end(), local_edges.begin(), local_edges.end());
}

// The Playmaker: Orchestrates the file read and thread dispatch
std::vector<std::tuple<int, int, float>> process_csv_cpu(std::string filepath, int num_threads) {
    std::vector<std::string> lines;
    std::ifstream file(filepath);
    std::string line;

    // Skip the CSV header
    std::getline(file, line);

    // I/O is fast; string parsing is slow. Load it all into memory first.
    while (std::getline(file, line)) {
        lines.push_back(line);
    }

    std::vector<std::tuple<int, int, float>> global_edges;
    std::vector<std::thread> workers;
    
    int total_lines = lines.size();
    if (total_lines == 0) return global_edges;

    int chunk_size = total_lines / num_threads;
    if (chunk_size == 0) { chunk_size = 1; num_threads = 1; }

    // Dispatch the threads to rip through the data
    for (int i = 0; i < num_threads; ++i) {
        int start = i * chunk_size;
        int end = (i == num_threads - 1) ? total_lines : (i + 1) * chunk_size;
        workers.emplace_back(parse_chunk, std::ref(lines), start, end, std::ref(global_edges));
    }

    // Gather
    for (auto& t : workers) {
        if (t.joinable()) t.join();
    }

    return global_edges;
}