#ifndef C_PARSER_V4_H
#define C_PARSER_V4_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float* features; // Flattened features: size (n_rows * 24)
    float* labels;   // size (n_rows)
    int n_rows;
    int n_cols;
} ParsedData;

// A highly optimized multi-threaded C parser for the dataset.
// Reads the CSV and outputs aligned flattened buffers for LibTorch.
ParsedData* parse_csv_c(const char* filepath, int num_threads);
void free_parsed_data(ParsedData* data);

#ifdef __cplusplus
}
#endif

#endif // C_PARSER_V4_H
