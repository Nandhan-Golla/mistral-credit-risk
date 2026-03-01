#include "c_parser_v4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <math.h>

#define MAX_LINES 100000
#define NUM_FEATURES 24
#define MAX_LINE_LEN 1024

// Precomputed statistics from Python's SimpleImputer(median) and StandardScaler
static float means[] = {5403.459283f, 1621.245798f, 145.752443f, 342.410423f, 0.855049f};
static float scales[] = {6104.064857f, 2923.864460f, 84.038714f, 64.376141f, 0.352052f};
static float medians[] = {3812.5f, 1188.5f, 128.0f, 360.0f, 1.0f};

// Shared data between threads
typedef struct {
    char** lines;
    int start_idx;
    int end_idx;
    float* out_features;
    float* out_labels;
} WorkerArgs;

// Helper to check missing string
static int is_missing(const char* s) {
    return (s == NULL || strlen(s) == 0 || strcmp(s, "missing") == 0);
}

// Map categorical strings into one-hot indices
// Returns the index within the 24-dim feature vector relative to categorical starting indices.
static void process_row(char* row_str, float* features, float* label) {
    // Zero out features
    memset(features, 0, NUM_FEATURES * sizeof(float));
    *label = 0.0f;

    char* cols[13] = {0};
    int col_idx = 0;
    char* token = row_str;
    char* prev = row_str;
    
    // Parse CSV handling empty values between commas correctly
    while (*token && col_idx < 13) {
        if (*token == ',' || *token == '\n' || *token == '\r') {
            *token = '\0';
            cols[col_idx++] = prev;
            prev = token + 1;
        }
        token++;
    }
    // last column if no trailing newline
    if (col_idx < 13 && prev < token) {
        cols[col_idx++] = prev;
    }

    if (col_idx < 13) return; // Malformed row

    // --- Numerics (cols 6, 7, 8, 9, 10) -> features 0-4 ---
    int num_indices[] = {6, 7, 8, 9, 10};
    for (int i = 0; i < 5; i++) {
        char* val = cols[num_indices[i]];
        float parsed = is_missing(val) ? medians[i] : atof(val);
        features[i] = (parsed - means[i]) / scales[i];
    }

    // --- Categoricals -> features 5 to 23 ---
    // Col 1: Gender (Female:5, Male:6, missing:7)
    if (strcmp(cols[1], "Female") == 0) features[5] = 1.0f;
    else if (strcmp(cols[1], "Male") == 0) features[6] = 1.0f;
    else features[7] = 1.0f;

    // Col 2: Married (No:8, Yes:9, missing:10)
    if (strcmp(cols[2], "No") == 0) features[8] = 1.0f;
    else if (strcmp(cols[2], "Yes") == 0) features[9] = 1.0f;
    else features[10] = 1.0f;

    // Col 3: Dependents (0:11, 1:12, 2:13, 3+:14, missing:15)
    if (strcmp(cols[3], "0") == 0) features[11] = 1.0f;
    else if (strcmp(cols[3], "1") == 0) features[12] = 1.0f;
    else if (strcmp(cols[3], "2") == 0) features[13] = 1.0f;
    else if (strcmp(cols[3], "3+") == 0) features[14] = 1.0f;
    else features[15] = 1.0f;

    // Col 4: Education (Graduate:16, Not Graduate:17)
    if (strcmp(cols[4], "Graduate") == 0) features[16] = 1.0f;
    else if (strcmp(cols[4], "Not Graduate") == 0) features[17] = 1.0f;

    // Col 5: Self_Employed (No:18, Yes:19, missing:20)
    if (strcmp(cols[5], "No") == 0) features[18] = 1.0f;
    else if (strcmp(cols[5], "Yes") == 0) features[19] = 1.0f;
    else features[20] = 1.0f;

    // Col 11: Property_Area (Rural:21, Semiurban:22, Urban:23)
    if (strcmp(cols[11], "Rural") == 0) features[21] = 1.0f;
    else if (strcmp(cols[11], "Semiurban") == 0) features[22] = 1.0f;
    else if (strcmp(cols[11], "Urban") == 0) features[23] = 1.0f;

    // --- Label -> Col 12 ---
    if (strcmp(cols[12], "Y") == 0) *label = 1.0f;
    else *label = 0.0f;
}

static void* worker_thread(void* arg) {
    WorkerArgs* args = (WorkerArgs*)arg;
    for (int i = args->start_idx; i < args->end_idx; i++) {
        process_row(args->lines[i], &args->out_features[i * NUM_FEATURES], &args->out_labels[i]);
    }
    return NULL;
}

ParsedData* parse_csv_c(const char* filepath, int num_threads) {
    FILE* fp = fopen(filepath, "r");
    if (!fp) return NULL;

    char buffer[MAX_LINE_LEN];
    // skip header
    if (!fgets(buffer, MAX_LINE_LEN, fp)) {
        fclose(fp);
        return NULL;
    }

    char** lines = (char**)malloc(MAX_LINES * sizeof(char*));
    int num_lines = 0;
    while (fgets(buffer, MAX_LINE_LEN, fp) && num_lines < MAX_LINES) {
        lines[num_lines++] = strdup(buffer);
    }
    fclose(fp);

    ParsedData* data = (ParsedData*)malloc(sizeof(ParsedData));
    data->n_rows = num_lines;
    data->n_cols = NUM_FEATURES;
    data->features = (float*)malloc(num_lines * NUM_FEATURES * sizeof(float));
    data->labels = (float*)malloc(num_lines * sizeof(float));

    if (num_threads <= 0) num_threads = 1;
    if (num_threads > num_lines) num_threads = num_lines;

    pthread_t* threads = (pthread_t*)malloc(num_threads * sizeof(pthread_t));
    WorkerArgs* args = (WorkerArgs*)malloc(num_threads * sizeof(WorkerArgs));

    int chunk = num_lines / num_threads;
    for (int i = 0; i < num_threads; i++) {
        args[i].lines = lines;
        args[i].start_idx = i * chunk;
        args[i].end_idx = (i == num_threads - 1) ? num_lines : (i + 1) * chunk;
        args[i].out_features = data->features;
        args[i].out_labels = data->labels;
        pthread_create(&threads[i], NULL, worker_thread, &args[i]);
    }

    for (int i = 0; i < num_threads; i++) {
        pthread_join(threads[i], NULL);
    }

    for (int i = 0; i < num_lines; i++) {
        free(lines[i]);
    }
    free(lines);
    free(threads);
    free(args);

    return data;
}

void free_parsed_data(ParsedData* data) {
    if (data) {
        free(data->features);
        free(data->labels);
        free(data);
    }
}
