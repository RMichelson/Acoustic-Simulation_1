// Force NVIDIA GPU usage
#ifdef _WIN32
extern "C" {
    __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
    __declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#pragma comment(lib, "libfftw3-3.lib")
#endif

#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include "fftw3.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cstring>
#include <algorithm>
#include <iomanip>
#include <sstream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ============== CONSTANTS ==============
int GRID_SIZE = 50;
const int GRID_PRESETS[] = { 30, 40, 50, 60, 80 };
const int NUM_GRID_PRESETS = 5;
int current_grid_preset = 2;
const float SOUND_SPEED_AIR = 343.0f;

// Room dimensions (half-sizes in meters) - NOW INDEPENDENT X/Y/Z
float ROOM_X = 10.0f;  // Half-size, so 20m total in X
float ROOM_Y = 10.0f;  // Half-size, so 20m total in Y
float ROOM_Z = 10.0f;  // Half-size, so 20m total in Z

// Grid spacing (computed from largest dimension for uniform spacing)
float GRID_SPACING = 0.4f;

void updateGridSpacing() {
    float maxDim = std::max({ ROOM_X, ROOM_Y, ROOM_Z });
    GRID_SPACING = (maxDim * 2.0f) / (GRID_SIZE - 1);
}

// ============== DIRECTIVITY ==============
bool use_directivity = true;  // Toggle with D key
float source_radius = 0.15f;   // Effective source radius in meters (like a small speaker)
// Larger = more directional at lower frequencies

// Bessel J1 approximation (good enough for directivity calculations)
float besselJ1(float x) {
    if (std::abs(x) < 1e-6f) return 0.5f * x;  // Small argument limit
    if (std::abs(x) < 3.0f) {
        // Polynomial approximation for small x
        float x2 = x * x;
        return x * (0.5f - x2 * (0.0625f - x2 * (0.00260417f - x2 * 0.0000542535f)));
    }
    // Asymptotic approximation for large x
    float ax = std::abs(x);
    float z = 3.0f / ax;
    float z2 = z * z;
    float theta = ax - 2.356194491f;  // x - 3π/4
    float p1 = 1.0f + z2 * (-0.1098628627e-2f + z2 * 0.2734510407e-4f);
    float q1 = z * (0.1490340022e-1f + z2 * (-0.6911147651e-4f));
    float amp = 0.79788456f / std::sqrt(ax);
    return (x > 0 ? 1.0f : -1.0f) * amp * (std::cos(theta) * p1 - std::sin(theta) * q1);
}

// Piston directivity: D(θ) = 2*J1(ka*sinθ)/(ka*sinθ)
// Returns 1.0 for on-axis, decreases off-axis (more so at high freq)
float pistonDirectivity(float angle, float frequency) {
    if (!use_directivity) return 1.0f;

    float k = 2.0f * (float)M_PI * frequency / SOUND_SPEED_AIR;  // wavenumber
    float ka = k * source_radius;
    float sinTheta = std::sin(angle);
    float x = ka * sinTheta;

    if (std::abs(x) < 1e-6f) return 1.0f;  // On-axis

    float D = 2.0f * besselJ1(x) / x;
    return std::max(0.0f, D);  // Clamp negative lobes for visualization
}

// ============== WALL MATERIALS ==============
struct WallMaterial {
    const char* name;
    float absorption[6];
    bool rigid;
    const char* description;
};

const WallMaterial MATERIALS[] = {
    {"Perfect Mirror",   {0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f}, true,  "Theoretical 100% reflection"},
    {"Concrete",         {0.01f, 0.01f, 0.02f, 0.02f, 0.02f, 0.03f}, true,  "Dense, hard surface"},
    {"Brick",            {0.02f, 0.02f, 0.03f, 0.04f, 0.05f, 0.05f}, true,  "Typical masonry wall"},
    {"Glass",            {0.03f, 0.03f, 0.02f, 0.02f, 0.02f, 0.02f}, true,  "Window/glass panel"},
    {"Plaster",          {0.02f, 0.02f, 0.03f, 0.04f, 0.05f, 0.05f}, true,  "Plastered wall"},
    {"Hardwood",         {0.10f, 0.07f, 0.05f, 0.04f, 0.04f, 0.04f}, true,  "Wood paneling/floor"},
    {"Drywall",          {0.08f, 0.11f, 0.05f, 0.03f, 0.03f, 0.03f}, true,  "Gypsum board"},
    {"Softwood Panel",   {0.10f, 0.11f, 0.10f, 0.08f, 0.08f, 0.11f}, true,  "Pine/cedar panels"},
    {"Heavy Curtain",    {0.14f, 0.35f, 0.53f, 0.75f, 0.70f, 0.60f}, true,  "Thick fabric drapes"},
    {"Carpet (thick)",   {0.08f, 0.25f, 0.55f, 0.70f, 0.70f, 0.65f}, true,  "Heavy carpet on floor"},
    {"Acoustic Foam",    {0.10f, 0.25f, 0.50f, 0.85f, 0.95f, 0.90f}, true,  "Studio foam panels"},
    {"Acoustic Panel",   {0.25f, 0.45f, 0.80f, 0.90f, 0.85f, 0.80f}, true,  "Professional absorber"},
    {"Anechoic",         {1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f}, true,  "Theoretical 0% reflection"}
};
const int NUM_MATERIALS = sizeof(MATERIALS) / sizeof(MATERIALS[0]);
int current_material = 1;

float getReflectionCoeff(float frequency) {
    const float freqs[6] = { 125.0f, 250.0f, 500.0f, 1000.0f, 2000.0f, 4000.0f };
    const float* abs = MATERIALS[current_material].absorption;
    if (frequency <= freqs[0]) return 1.0f - abs[0];
    if (frequency >= freqs[5]) return 1.0f - abs[5];
    for (int i = 0; i < 5; i++) {
        if (frequency >= freqs[i] && frequency < freqs[i + 1]) {
            float t = (frequency - freqs[i]) / (freqs[i + 1] - freqs[i]);
            float absorption = abs[i] + t * (abs[i + 1] - abs[i]);
            return 1.0f - absorption;
        }
    }
    return 1.0f - abs[5];
}

// ============== WAVE COMPONENT ==============
struct WaveComponent {
    float frequency;
    float start_time;
    float source_x, source_y, source_z;  // World coordinates
    float source_dir_x, source_dir_y, source_dir_z;  // Source facing direction (unit vector)
    int reflection_type;
    float phase_shift;
    float amplitude_scale;
    int source_id;
};

// ============== GLOBALS ==============
std::vector<WaveComponent> wave_components;
float wave_speed = SOUND_SPEED_AIR;
float time_scale = 0.05f;
float amplitude = 1.5f;
float time_elapsed = 0.0f;
bool is_running = true;
bool show_cube = true;
bool show_labels = true;
bool use_finite_difference = false;
bool use_pseudo_spectral = false;
bool use_volume_rendering = false;
bool use_edge_fade = true;  // Toggle with E key - adds depth effect to volume rendering
bool speaker_mode = true;   // Toggle with S key - cardioid pattern (speaker in cabinet)
int reflection_order = 1;

float preset_frequencies_1[4] = { 50.0f, 100.0f, 440.0f, 1000.0f };
float preset_frequencies_2[4] = { 60.0f, 200.0f, 880.0f, 2000.0f };

bool inputting_freq = false;
int input_target_key = -1;
std::string freq_input_buffer = "";

// Room dimension input
bool inputting_room = false;
int room_input_axis = 0;  // 0=X, 1=Y, 2=Z
std::string room_input_buffer = "";

// Source radius input
bool inputting_radius = false;
std::string radius_input_buffer = "";

float rotX = -30.0f, rotY = 45.0f;
float zoom = 50.0f;

float* wave_grid = nullptr;
float* wave_grid_prev = nullptr;
float* wave_grid_next = nullptr;
float* freq_grid = nullptr;

inline float& waveAt(int i, int j, int k) { return wave_grid[i + j * GRID_SIZE + k * GRID_SIZE * GRID_SIZE]; }
inline float& wavePrevAt(int i, int j, int k) { return wave_grid_prev[i + j * GRID_SIZE + k * GRID_SIZE * GRID_SIZE]; }
inline float& waveNextAt(int i, int j, int k) { return wave_grid_next[i + j * GRID_SIZE + k * GRID_SIZE * GRID_SIZE]; }
inline float& freqAt(int i, int j, int k) { return freq_grid[i + j * GRID_SIZE + k * GRID_SIZE * GRID_SIZE]; }

fftw_complex* wave_fft = nullptr;
fftw_complex* velocity_fft = nullptr;
double* wave_real = nullptr;
double* velocity_real = nullptr;
fftw_plan forward_plan, backward_plan;
fftw_plan velocity_forward_plan, velocity_backward_plan;
double* kx = nullptr;
double* ky = nullptr;
double* kz = nullptr;

// Source positions (in grid coordinates)
float source1_x, source1_y, source1_z;
float source2_x, source2_y, source2_z;

// Source directions (world coordinates, unit vectors) - point toward room center by default
glm::vec3 source1_dir = glm::vec3(1, 0, 0);
glm::vec3 source2_dir = glm::vec3(-1, 0, 0);

void updateSourcePositions() {
    // Place sources at 10% and 90% along X axis, centered in Y and Z
    source1_x = GRID_SIZE * 0.1f;
    source1_y = GRID_SIZE / 2.0f;
    source1_z = GRID_SIZE / 2.0f;
    source2_x = GRID_SIZE * 0.9f;
    source2_y = GRID_SIZE / 2.0f;
    source2_z = GRID_SIZE / 2.0f;

    // Sources face toward center
    source1_dir = glm::normalize(glm::vec3(1, 0, 0));
    source2_dir = glm::normalize(glm::vec3(-1, 0, 0));
}

int g_windowWidth = 800;
int g_windowHeight = 600;

GLuint volumeTexture = 0;
GLuint freqTexture = 0;
bool g_texturesNeedResize = true;
int g_lastTextureSize = 0;

void framebufferSizeCallback(GLFWwindow* window, int width, int height) {
    g_windowWidth = width;
    g_windowHeight = height;
    glViewport(0, 0, width, height);
}

// ============== COORDINATE TRANSFORMS ==============
float gridToWorldX(float grid_i) {
    return (grid_i / (GRID_SIZE - 1) * 2.0f - 1.0f) * ROOM_X;
}
float gridToWorldY(float grid_j) {
    return (grid_j / (GRID_SIZE - 1) * 2.0f - 1.0f) * ROOM_Y;
}
float gridToWorldZ(float grid_k) {
    return (grid_k / (GRID_SIZE - 1) * 2.0f - 1.0f) * ROOM_Z;
}

float worldToGridX(float world_x) {
    return ((world_x / ROOM_X + 1.0f) / 2.0f) * (GRID_SIZE - 1);
}
float worldToGridY(float world_y) {
    return ((world_y / ROOM_Y + 1.0f) / 2.0f) * (GRID_SIZE - 1);
}
float worldToGridZ(float world_z) {
    return ((world_z / ROOM_Z + 1.0f) / 2.0f) * (GRID_SIZE - 1);
}

bool isInsideRoom(float x, float y, float z) {
    return std::abs(x) <= ROOM_X && std::abs(y) <= ROOM_Y && std::abs(z) <= ROOM_Z;
}

float getWavelength(float frequency) {
    return SOUND_SPEED_AIR / frequency;
}

// ============== GRID MEMORY ==============
void allocateGrids() {
    int n = GRID_SIZE * GRID_SIZE * GRID_SIZE;
    wave_grid = new float[n]();
    wave_grid_prev = new float[n]();
    wave_grid_next = new float[n]();
    freq_grid = new float[n]();
    for (int i = 0; i < n; i++) freq_grid[i] = 0.5f;
}

void freeGrids() {
    delete[] wave_grid; wave_grid = nullptr;
    delete[] wave_grid_prev; wave_grid_prev = nullptr;
    delete[] wave_grid_next; wave_grid_next = nullptr;
    delete[] freq_grid; freq_grid = nullptr;
}

void hsvToRgb(float h, float s, float v, float& r, float& g, float& b) {
    int i = (int)(h * 6.0f);
    float f = h * 6.0f - i;
    float p = v * (1.0f - s);
    float q = v * (1.0f - f * s);
    float t = v * (1.0f - (1.0f - f) * s);
    switch (i % 6) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    case 5: r = v; g = p; b = q; break;
    }
}

// ============== FFTW ==============
void initializeFFTW() {
    int n = GRID_SIZE * GRID_SIZE * GRID_SIZE;
    int n_complex = GRID_SIZE * GRID_SIZE * (GRID_SIZE / 2 + 1);

    wave_real = (double*)fftw_malloc(sizeof(double) * n);
    velocity_real = (double*)fftw_malloc(sizeof(double) * n);
    wave_fft = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n_complex);
    velocity_fft = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n_complex);

    forward_plan = fftw_plan_dft_r2c_3d(GRID_SIZE, GRID_SIZE, GRID_SIZE, wave_real, wave_fft, FFTW_ESTIMATE);
    backward_plan = fftw_plan_dft_c2r_3d(GRID_SIZE, GRID_SIZE, GRID_SIZE, wave_fft, wave_real, FFTW_ESTIMATE);
    velocity_forward_plan = fftw_plan_dft_r2c_3d(GRID_SIZE, GRID_SIZE, GRID_SIZE, velocity_real, velocity_fft, FFTW_ESTIMATE);
    velocity_backward_plan = fftw_plan_dft_c2r_3d(GRID_SIZE, GRID_SIZE, GRID_SIZE, velocity_fft, velocity_real, FFTW_ESTIMATE);

    kx = new double[GRID_SIZE];
    ky = new double[GRID_SIZE];
    kz = new double[GRID_SIZE / 2 + 1];

    float avgSpacing = (ROOM_X + ROOM_Y + ROOM_Z) * 2.0f / (3.0f * (GRID_SIZE - 1));
    double dk = 2.0 * M_PI / (GRID_SIZE * avgSpacing);
    for (int i = 0; i < GRID_SIZE; i++) {
        if (i <= GRID_SIZE / 2) { kx[i] = i * dk; ky[i] = i * dk; }
        else { kx[i] = (i - GRID_SIZE) * dk; ky[i] = (i - GRID_SIZE) * dk; }
    }
    for (int i = 0; i < GRID_SIZE / 2 + 1; i++) kz[i] = i * dk;

    memset(wave_real, 0, sizeof(double) * n);
    memset(velocity_real, 0, sizeof(double) * n);
}

void cleanupFFTW() {
    if (wave_real) fftw_free(wave_real);
    if (velocity_real) fftw_free(velocity_real);
    if (wave_fft) fftw_free(wave_fft);
    if (velocity_fft) fftw_free(velocity_fft);
    fftw_destroy_plan(forward_plan);
    fftw_destroy_plan(backward_plan);
    fftw_destroy_plan(velocity_forward_plan);
    fftw_destroy_plan(velocity_backward_plan);
    delete[] kx; delete[] ky; delete[] kz;
    kx = ky = kz = nullptr;
    wave_real = velocity_real = nullptr;
    wave_fft = velocity_fft = nullptr;
}

// ============== BOUNDARY ==============
void applyBoundaryWindow() {
    const float absorbing_width = 1.5f;
    const float absorption_strength = 0.05f;

    for (int i = 0; i < GRID_SIZE; i++) {
        for (int j = 0; j < GRID_SIZE; j++) {
            for (int k = 0; k < GRID_SIZE; k++) {
                float x = gridToWorldX((float)i);
                float y = gridToWorldY((float)j);
                float z = gridToWorldZ((float)k);

                if (!isInsideRoom(x, y, z)) {
                    int idx = i + j * GRID_SIZE + k * GRID_SIZE * GRID_SIZE;
                    wave_real[idx] = 0.0;
                    velocity_real[idx] = 0.0;
                    continue;
                }

                float dist_x_neg = (float)i;
                float dist_x_pos = (float)(GRID_SIZE - 1 - i);
                float dist_y_neg = (float)j;
                float dist_y_pos = (float)(GRID_SIZE - 1 - j);
                float dist_z_neg = (float)k;
                float dist_z_pos = (float)(GRID_SIZE - 1 - k);
                float min_dist = std::min({ dist_x_neg, dist_x_pos, dist_y_neg, dist_y_pos, dist_z_neg, dist_z_pos });

                if (min_dist < absorbing_width) {
                    float absorption = absorption_strength * (float)pow((absorbing_width - min_dist) / absorbing_width, 2);
                    int idx = i + j * GRID_SIZE + k * GRID_SIZE * GRID_SIZE;
                    wave_real[idx] *= (1.0 - absorption);
                    velocity_real[idx] *= (1.0 - absorption);
                }
            }
        }
    }
}

// ============== PSEUDO-SPECTRAL ==============
void addSourcePseudoSpectral(float dt) {
    for (const auto& comp : wave_components) {
        if (comp.reflection_type == 0) {
            float wave_time = time_elapsed - comp.start_time;
            if (wave_time < 0) continue;

            float omega = 2.0f * (float)M_PI * comp.frequency;
            float source_val = amplitude * cos(omega * wave_time) * 0.5f;

            float gx = worldToGridX(comp.source_x);
            float gy = worldToGridY(comp.source_y);
            float gz = worldToGridZ(comp.source_z);

            const float source_radius_cells = 3.0f;
            int sr = (int)ceil(source_radius_cells);

            for (int di = -sr; di <= sr; di++) {
                for (int dj = -sr; dj <= sr; dj++) {
                    for (int dk = -sr; dk <= sr; dk++) {
                        int i = (int)gx + di;
                        int j = (int)gy + dj;
                        int k = (int)gz + dk;

                        if (i >= 0 && i < GRID_SIZE && j >= 0 && j < GRID_SIZE && k >= 0 && k < GRID_SIZE) {
                            float dx = (float)i - gx;
                            float dy = (float)j - gy;
                            float dz = (float)k - gz;
                            float r = sqrt(dx * dx + dy * dy + dz * dz);

                            if (r <= source_radius_cells) {
                                float window = 0.5f * (1.0f + cos((float)M_PI * r / source_radius_cells));
                                int idx = i + j * GRID_SIZE + k * GRID_SIZE * GRID_SIZE;
                                velocity_real[idx] += source_val * window;
                            }
                        }
                    }
                }
            }
        }
    }
}

void updateWavesPseudoSpectral(float dt) {
    if (!is_running) return;

    time_elapsed += dt;
    addSourcePseudoSpectral(dt);
    applyBoundaryWindow();

    fftw_execute(forward_plan);
    fftw_execute(velocity_forward_plan);

    double c2 = wave_speed * wave_speed;
    float avgSpacing = (ROOM_X + ROOM_Y + ROOM_Z) * 2.0f / (3.0f * (GRID_SIZE - 1));
    double kmax = M_PI / avgSpacing;

    for (int i = 0; i < GRID_SIZE; i++) {
        for (int j = 0; j < GRID_SIZE; j++) {
            for (int k = 0; k < GRID_SIZE / 2 + 1; k++) {
                int idx = k + j * (GRID_SIZE / 2 + 1) + i * GRID_SIZE * (GRID_SIZE / 2 + 1);

                double k2 = kx[i] * kx[i] + ky[j] * ky[j] + kz[k] * kz[k];
                double k_mag = sqrt(k2);

                double filter = 1.0;
                if (k_mag > 0.9 * kmax) filter = exp(-pow((k_mag - 0.9 * kmax) / (0.1 * kmax), 4));

                double u_real = wave_fft[idx][0] * filter;
                double u_imag = wave_fft[idx][1] * filter;
                double v_real = velocity_fft[idx][0] * filter;
                double v_imag = velocity_fft[idx][1] * filter;

                wave_fft[idx][0] = u_real + v_real * dt;
                wave_fft[idx][1] = u_imag + v_imag * dt;
                velocity_fft[idx][0] = v_real - c2 * k2 * u_real * dt;
                velocity_fft[idx][1] = v_imag - c2 * k2 * u_imag * dt;

                double damping = 1.0 - 0.00001 * k2 * dt;
                if (damping < 0.9999) damping = 0.9999;
                velocity_fft[idx][0] *= damping;
                velocity_fft[idx][1] *= damping;
            }
        }
    }

    fftw_execute(backward_plan);
    fftw_execute(velocity_backward_plan);

    double norm = 1.0 / (GRID_SIZE * GRID_SIZE * GRID_SIZE);
    for (int i = 0; i < GRID_SIZE * GRID_SIZE * GRID_SIZE; i++) {
        wave_real[i] *= norm;
        velocity_real[i] *= norm;
    }

    applyBoundaryWindow();

    for (int i = 0; i < GRID_SIZE; i++) {
        for (int j = 0; j < GRID_SIZE; j++) {
            for (int k = 0; k < GRID_SIZE; k++) {
                int idx = i + j * GRID_SIZE + k * GRID_SIZE * GRID_SIZE;
                waveAt(i, j, k) = (float)wave_real[idx];
            }
        }
    }
}

// ============== FINITE DIFFERENCE ==============
void injectSource(float frequency, float amp, float time, int source_id) {
    int sx, sy, sz;
    if (source_id == 1) { sx = (int)source1_x; sy = (int)source1_y; sz = (int)source1_z; }
    else { sx = (int)source2_x; sy = (int)source2_y; sz = (int)source2_z; }

    if (sx >= 0 && sx < GRID_SIZE && sy >= 0 && sy < GRID_SIZE && sz >= 0 && sz < GRID_SIZE) {
        float value = amp * sin(2.0f * (float)M_PI * frequency * time);
        waveAt(sx, sy, sz) += value;
    }
}

void applyBoundaryConditions() {
    for (int i = 0; i < GRID_SIZE; ++i) {
        for (int j = 0; j < GRID_SIZE; ++j) {
            for (int k = 0; k < GRID_SIZE; ++k) {
                float x = gridToWorldX((float)i);
                float y = gridToWorldY((float)j);
                float z = gridToWorldZ((float)k);

                bool at_boundary = (i <= 1 || i >= GRID_SIZE - 2 ||
                    j <= 1 || j >= GRID_SIZE - 2 ||
                    k <= 1 || k >= GRID_SIZE - 2);

                if (at_boundary) {
                    float ref_500 = 1.0f - MATERIALS[current_material].absorption[2];
                    waveNextAt(i, j, k) *= ref_500;
                }
                if (!isInsideRoom(x, y, z)) {
                    waveNextAt(i, j, k) = 0.0f;
                    waveAt(i, j, k) = 0.0f;
                    wavePrevAt(i, j, k) = 0.0f;
                }
            }
        }
    }
}

void updateWavesFiniteDifference(float dt) {
    if (!is_running) return;
    time_elapsed += dt;

    for (const auto& comp : wave_components) {
        if (comp.reflection_type == 0)
            injectSource(comp.frequency, amplitude * 0.1f * dt, time_elapsed, comp.source_id);
    }

    float c2 = wave_speed * wave_speed;
    float dt2 = dt * dt;
    float avgSpacing = (ROOM_X + ROOM_Y + ROOM_Z) * 2.0f / (3.0f * (GRID_SIZE - 1));
    float dx2 = avgSpacing * avgSpacing;
    float factor = c2 * dt2 / dx2;
    if (factor > 0.5f) factor = 0.5f;

    for (int i = 1; i < GRID_SIZE - 1; ++i) {
        for (int j = 1; j < GRID_SIZE - 1; ++j) {
            for (int k = 1; k < GRID_SIZE - 1; ++k) {
                float laplacian = waveAt(i + 1, j, k) + waveAt(i - 1, j, k) +
                    waveAt(i, j + 1, k) + waveAt(i, j - 1, k) +
                    waveAt(i, j, k + 1) + waveAt(i, j, k - 1) - 6.0f * waveAt(i, j, k);

                waveNextAt(i, j, k) = 2.0f * waveAt(i, j, k) - wavePrevAt(i, j, k) + factor * laplacian;
                waveNextAt(i, j, k) *= 0.9995f;
            }
        }
    }

    applyBoundaryConditions();
    int grid_bytes = GRID_SIZE * GRID_SIZE * GRID_SIZE * sizeof(float);
    memcpy(wave_grid_prev, wave_grid, grid_bytes);
    memcpy(wave_grid, wave_grid_next, grid_bytes);
}

// ============== ANALYTICAL WITH DIRECTIVITY ==============
void calculateWaveHeight(int i, int j, int k, float t) {
    float x = gridToWorldX((float)i);
    float y = gridToWorldY((float)j);
    float z = gridToWorldZ((float)k);

    if (!isInsideRoom(x, y, z)) {
        waveAt(i, j, k) = 0.0f;
        freqAt(i, j, k) = 0.5f;
        return;
    }

    float total_height = 0.0f;

    const int MAX_FREQS = 8;
    float freq_energy[MAX_FREQS] = { 0 };
    float freq_values[MAX_FREQS] = { 0 };
    int num_freqs = 0;

    float min_freq = 50.0f, max_freq = 2000.0f;

    for (const auto& comp : wave_components) {
        float wave_time = t - comp.start_time;
        if (wave_time < 0) continue;

        float dx = x - comp.source_x;
        float dy = y - comp.source_y;
        float dz = z - comp.source_z;
        float distance = sqrt(dx * dx + dy * dy + dz * dz);

        float travel_time = distance / wave_speed;
        if (wave_time >= travel_time) {
            float real_wavelength = getWavelength(comp.frequency);
            float phase = 2.0f * (float)M_PI * (comp.frequency * wave_time - distance / real_wavelength) + comp.phase_shift;

            float spreading = 1.0f / std::max(0.5f, distance);

            float directivity = 1.0f;
            if ((use_directivity || speaker_mode) && distance > 0.1f) {
                glm::vec3 toPoint = glm::normalize(glm::vec3(dx, dy, dz));
                glm::vec3 srcDir = glm::vec3(comp.source_dir_x, comp.source_dir_y, comp.source_dir_z);

                float cosAngle = glm::dot(srcDir, toPoint);
                cosAngle = glm::clamp(cosAngle, -1.0f, 1.0f);
                float angle = std::acos(cosAngle);

                // Piston directivity: frequency-dependent beaming (high freq = narrow)
                if (use_directivity) {
                    directivity = pistonDirectivity(angle, comp.frequency);
                }

                // Speaker mode: cardioid baffle effect (cabinet blocks rear radiation)
                // Only applies to direct sound, not reflections (which come from image sources)
                if (speaker_mode && comp.reflection_type == 0) {
                    float cardioid = 0.5f * (1.0f + cosAngle);  // 1.0 front, 0.5 side, 0.0 back
                    directivity *= cardioid;
                }
            }

            float contribution = amplitude * spreading * comp.amplitude_scale * directivity * sin(phase);
            total_height += contribution;

            int freq_idx = -1;
            for (int fi = 0; fi < num_freqs; fi++) {
                if (std::abs(freq_values[fi] - comp.frequency) < 0.1f) {
                    freq_idx = fi;
                    break;
                }
            }
            if (freq_idx < 0 && num_freqs < MAX_FREQS) {
                freq_idx = num_freqs++;
                freq_values[freq_idx] = comp.frequency;
            }
            if (freq_idx >= 0) {
                freq_energy[freq_idx] += std::abs(contribution);
            }
        }
    }

    waveAt(i, j, k) = total_height;

    if (num_freqs == 0) {
        freqAt(i, j, k) = 0.5f;
    }
    else {
        float max_energy = 0.0f;
        for (int fi = 0; fi < num_freqs; fi++) {
            if (freq_energy[fi] > max_energy) max_energy = freq_energy[fi];
        }

        if (max_energy > 0.0f) {
            float total_weight = 0.0f;
            float weighted_freq = 0.0f;
            for (int fi = 0; fi < num_freqs; fi++) {
                float ratio = freq_energy[fi] / max_energy;
                float weight = ratio * ratio * ratio;
                float freq_norm = (log(freq_values[fi]) - log(min_freq)) / (log(max_freq) - log(min_freq));
                weighted_freq += weight * freq_norm;
                total_weight += weight;
            }
            freqAt(i, j, k) = std::max(0.0f, std::min(1.0f, weighted_freq / total_weight));
        }
        else {
            freqAt(i, j, k) = 0.5f;
        }
    }
}

// ============== UPDATE DISPATCHER ==============
void updateWaves(float dt) {
    if (use_pseudo_spectral) {
        const int substeps = 4;
        float sub_dt = dt / substeps;
        for (int s = 0; s < substeps; s++) updateWavesPseudoSpectral(sub_dt);

        for (int i = 0; i < GRID_SIZE; i++) {
            for (int j = 0; j < GRID_SIZE; j++) {
                for (int k = 0; k < GRID_SIZE; k++) {
                    int idx = i + j * GRID_SIZE + k * GRID_SIZE * GRID_SIZE;
                    float vel = (float)std::abs(velocity_real[idx]);
                    float pos = std::abs(waveAt(i, j, k));
                    freqAt(i, j, k) = (pos > 0.01f) ? std::min(1.0f, vel / (pos + 0.1f) * 0.1f) : 0.5f;
                }
            }
        }
    }
    else if (use_finite_difference) {
        updateWavesFiniteDifference(dt);
        for (int i = 1; i < GRID_SIZE - 1; i++) {
            for (int j = 1; j < GRID_SIZE - 1; j++) {
                for (int k = 1; k < GRID_SIZE - 1; k++) {
                    float laplacian = std::abs(waveAt(i + 1, j, k) + waveAt(i - 1, j, k) +
                        waveAt(i, j + 1, k) + waveAt(i, j - 1, k) +
                        waveAt(i, j, k + 1) + waveAt(i, j, k - 1) - 6.0f * waveAt(i, j, k));
                    float pos = std::abs(waveAt(i, j, k));
                    freqAt(i, j, k) = (pos > 0.01f) ? std::min(1.0f, laplacian / (pos + 0.1f) * 0.5f) : 0.5f;
                }
            }
        }
    }
    else {
        if (!is_running) return;
        time_elapsed += dt;
        for (int i = 0; i < GRID_SIZE; ++i)
            for (int j = 0; j < GRID_SIZE; ++j)
                for (int k = 0; k < GRID_SIZE; ++k)
                    calculateWaveHeight(i, j, k, time_elapsed);
    }
}

// ============== IMAGE SOURCE METHOD ==============
void addReflectionComponents(float frequency, float start_time, int source_id) {
    float src_wx, src_wy, src_wz;
    glm::vec3 src_dir;
    if (source_id == 1) {
        src_wx = gridToWorldX(source1_x);
        src_wy = gridToWorldY(source1_y);
        src_wz = gridToWorldZ(source1_z);
        src_dir = source1_dir;
    }
    else {
        src_wx = gridToWorldX(source2_x);
        src_wy = gridToWorldY(source2_y);
        src_wz = gridToWorldZ(source2_z);
        src_dir = source2_dir;
    }

    float ref_coeff = getReflectionCoeff(frequency);
    int max_order = reflection_order;
    int component_count = 0;

    for (int nx = -max_order; nx <= max_order; nx++) {
        for (int ny = -max_order; ny <= max_order; ny++) {
            for (int nz = -max_order; nz <= max_order; nz++) {
                int order = std::abs(nx) + std::abs(ny) + std::abs(nz);
                if (order > max_order) continue;

                // Speaker mode: skip the back-wall reflection (speaker mounted flush on wall)
                // Source 1 is near -X wall, so skip nx=-1 reflection (no space to bounce)
                // Source 2 is near +X wall, so skip nx=+1 reflection
                if (speaker_mode && order == 1) {
                    if (source_id == 1 && nx == -1 && ny == 0 && nz == 0) continue;
                    if (source_id == 2 && nx == 1 && ny == 0 && nz == 0) continue;
                }

                float img_wx = ((nx % 2 == 0) ? src_wx : -src_wx) + 2.0f * nx * ROOM_X;
                float img_wy = ((ny % 2 == 0) ? src_wy : -src_wy) + 2.0f * ny * ROOM_Y;
                float img_wz = ((nz % 2 == 0) ? src_wz : -src_wz) + 2.0f * nz * ROOM_Z;

                glm::vec3 img_dir = src_dir;
                if (nx % 2 != 0) img_dir.x = -img_dir.x;
                if (ny % 2 != 0) img_dir.y = -img_dir.y;
                if (nz % 2 != 0) img_dir.z = -img_dir.z;

                float amp = (float)std::pow(ref_coeff, order);
                float phase = MATERIALS[current_material].rigid ? 0.0f : (order * (float)M_PI);

                WaveComponent comp;
                comp.frequency = frequency;
                comp.start_time = start_time;
                comp.source_x = img_wx;
                comp.source_y = img_wy;
                comp.source_z = img_wz;
                comp.source_dir_x = img_dir.x;
                comp.source_dir_y = img_dir.y;
                comp.source_dir_z = img_dir.z;
                comp.reflection_type = order;
                comp.phase_shift = phase;
                comp.amplitude_scale = amp;
                comp.source_id = source_id;

                wave_components.push_back(comp);
                component_count++;
            }
        }
    }

    std::cout << "Added " << frequency << " Hz to Source " << source_id;
    float wl_m = getWavelength(frequency);
    std::cout << " (λ=" << std::fixed << std::setprecision(2) << wl_m << "m)";
    std::cout << " [" << component_count << " sources, order " << max_order;
    std::cout << ", R=" << std::setprecision(0) << (ref_coeff * 100) << "%";
    if (use_directivity) {
        float ka = 2.0f * (float)M_PI * frequency / SOUND_SPEED_AIR * source_radius;
        std::cout << ", ka=" << std::setprecision(1) << ka;
    }
    if (speaker_mode) std::cout << ", CARDIOID";
    std::cout << "]\n";
}

void addWaveSource(float frequency, int source_id) {
    addReflectionComponents(frequency, time_elapsed, source_id);
}

bool g_needsTimeReset = false;

void resetSimulation() {
    wave_components.clear();
    time_elapsed = 0.0f;
    g_needsTimeReset = true;

    for (int i = 0; i < GRID_SIZE; i++)
        for (int j = 0; j < GRID_SIZE; j++)
            for (int k = 0; k < GRID_SIZE; k++) {
                waveAt(i, j, k) = 0.0f;
                wavePrevAt(i, j, k) = 0.0f;
                waveNextAt(i, j, k) = 0.0f;
                freqAt(i, j, k) = 0.5f;
            }

    if (wave_real && velocity_real) {
        memset(wave_real, 0, sizeof(double) * GRID_SIZE * GRID_SIZE * GRID_SIZE);
        memset(velocity_real, 0, sizeof(double) * GRID_SIZE * GRID_SIZE * GRID_SIZE);
    }
    std::cout << "Reset\n";
}

void setRoomDimensions(float x, float y, float z) {
    ROOM_X = x / 2.0f;
    ROOM_Y = y / 2.0f;
    ROOM_Z = z / 2.0f;
    updateGridSpacing();

    cleanupFFTW();
    initializeFFTW();

    updateSourcePositions();

    float maxDim = std::max({ ROOM_X, ROOM_Y, ROOM_Z });
    zoom = maxDim * 5.0f;

    resetSimulation();
    std::cout << "Room: " << (ROOM_X * 2.0f) << "m x " << (ROOM_Y * 2.0f) << "m x " << (ROOM_Z * 2.0f) << "m\n";
}

void setGridSize(int preset_index) {
    if (preset_index < 0) preset_index = NUM_GRID_PRESETS - 1;
    if (preset_index >= NUM_GRID_PRESETS) preset_index = 0;
    current_grid_preset = preset_index;
    int new_size = GRID_PRESETS[current_grid_preset];

    if (new_size == GRID_SIZE) return;

    freeGrids();
    cleanupFFTW();

    GRID_SIZE = new_size;
    updateGridSpacing();

    allocateGrids();
    initializeFFTW();
    updateSourcePositions();

    wave_components.clear();
    time_elapsed = 0.0f;
    g_needsTimeReset = true;
    g_texturesNeedResize = true;

    std::cout << "Grid: " << GRID_SIZE << "³ (" << (GRID_SIZE * GRID_SIZE * GRID_SIZE) << " cells)\n";
}

// ============== LABEL RENDERING ==============
void addDigitLines(std::vector<float>& verts, float x, float y, float z, float size, int digit) {
    bool segs[10][7] = {
        {1,1,1,1,1,1,0}, {0,1,1,0,0,0,0}, {1,1,0,1,1,0,1}, {1,1,1,1,0,0,1}, {0,1,1,0,0,1,1},
        {1,0,1,1,0,1,1}, {1,0,1,1,1,1,1}, {1,1,1,0,0,0,0}, {1,1,1,1,1,1,1}, {1,1,1,1,0,1,1}
    };
    if (digit < 0 || digit > 9) return;
    float w = size * 0.5f, h = size;
    if (segs[digit][0]) { verts.insert(verts.end(), { x, y + h, z, x + w, y + h, z }); }
    if (segs[digit][1]) { verts.insert(verts.end(), { x + w, y + h, z, x + w, y + h * 0.5f, z }); }
    if (segs[digit][2]) { verts.insert(verts.end(), { x + w, y + h * 0.5f, z, x + w, y, z }); }
    if (segs[digit][3]) { verts.insert(verts.end(), { x, y, z, x + w, y, z }); }
    if (segs[digit][4]) { verts.insert(verts.end(), { x, y, z, x, y + h * 0.5f, z }); }
    if (segs[digit][5]) { verts.insert(verts.end(), { x, y + h * 0.5f, z, x, y + h, z }); }
    if (segs[digit][6]) { verts.insert(verts.end(), { x, y + h * 0.5f, z, x + w, y + h * 0.5f, z }); }
}

void addTextLines(std::vector<float>& verts, float x, float y, float z, float size, const std::string& text) {
    float spacing = size * 0.7f;
    for (size_t i = 0; i < text.size(); i++) {
        char c = text[i];
        if (c >= '0' && c <= '9') {
            addDigitLines(verts, x + i * spacing, y, z, size, c - '0');
        }
        else if (c == 'm') {
            float cx = x + i * spacing;
            verts.insert(verts.end(), { cx, y, z, cx, y + size, z });
            verts.insert(verts.end(), { cx, y + size, z, cx + size * 0.25f, y + size * 0.5f, z });
            verts.insert(verts.end(), { cx + size * 0.25f, y + size * 0.5f, z, cx + size * 0.5f, y + size, z });
            verts.insert(verts.end(), { cx + size * 0.5f, y + size, z, cx + size * 0.5f, y, z });
        }
    }
}

// ============== MATERIAL FUNCTIONS ==============
void setWallMaterial(int index) {
    if (index < 0) index = NUM_MATERIALS - 1;
    if (index >= NUM_MATERIALS) index = 0;
    current_material = index;
    float ref_1k = 1.0f - MATERIALS[current_material].absorption[3];
    std::cout << "Wall: " << MATERIALS[current_material].name
        << " (" << (int)(ref_1k * 100) << "% @ 1kHz) - "
        << MATERIALS[current_material].description << "\n";
}

void cycleWallMaterial(int direction) {
    setWallMaterial(current_material + direction);
}

void printMaterialList() {
    std::cout << "\n=== Wall Materials (reflection @ 125/500/2k Hz) ===\n";
    for (int i = 0; i < NUM_MATERIALS; i++) {
        std::cout << (i == current_material ? " >> " : "    ");
        std::cout << MATERIALS[i].name << " (";
        std::cout << (int)((1.0f - MATERIALS[i].absorption[0]) * 100) << "/";
        std::cout << (int)((1.0f - MATERIALS[i].absorption[2]) * 100) << "/";
        std::cout << (int)((1.0f - MATERIALS[i].absorption[4]) * 100) << "%)";
        if (i == current_material) std::cout << " [CURRENT]";
        std::cout << "\n";
    }
    std::cout << "==================================================\n";
}

// ============== SHADERS ==============
GLuint createPointShader() {
    const char* vs = R"(
#version 330 core
layout(location=0) in vec3 pos;
layout(location=1) in vec4 col;
out vec4 vCol;
uniform mat4 mvp;
void main(){
    gl_Position = mvp * vec4(pos,1.0);
    gl_PointSize = 4.0;
    vCol = col;
})";
    const char* fs = R"(
#version 330 core
in vec4 vCol;
out vec4 fragColor;
void main(){ fragColor = vCol; })";
    GLuint v = glCreateShader(GL_VERTEX_SHADER); glShaderSource(v, 1, &vs, 0); glCompileShader(v);
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER); glShaderSource(f, 1, &fs, 0); glCompileShader(f);
    GLuint p = glCreateProgram(); glAttachShader(p, v); glAttachShader(p, f); glLinkProgram(p);
    glDeleteShader(v); glDeleteShader(f);
    return p;
}

GLuint createLineShader() {
    const char* vs = R"(
#version 330 core
layout(location=0) in vec3 pos;
uniform mat4 mvp;
uniform vec4 col;
out vec4 vCol;
void main(){ gl_Position = mvp * vec4(pos,1.0); vCol = col; })";
    const char* fs = R"(
#version 330 core
in vec4 vCol;
out vec4 fragColor;
void main(){ fragColor = vCol; })";
    GLuint v = glCreateShader(GL_VERTEX_SHADER); glShaderSource(v, 1, &vs, 0); glCompileShader(v);
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER); glShaderSource(f, 1, &fs, 0); glCompileShader(f);
    GLuint p = glCreateProgram(); glAttachShader(p, v); glAttachShader(p, f); glLinkProgram(p);
    glDeleteShader(v); glDeleteShader(f);
    return p;
}

GLuint createVolumeShader() {
    const char* vs = R"(
#version 330 core
layout(location=0) in vec2 pos;
out vec2 uv;
void main(){ gl_Position = vec4(pos, 0.0, 1.0); uv = pos * 0.5 + 0.5; })";

    const char* fs = R"(
#version 330 core
in vec2 uv;
out vec4 fragColor;

uniform sampler3D volumeTex;
uniform sampler3D freqTex;
uniform mat4 invMVP;
uniform vec3 roomSize;
uniform float amplitude;
uniform int edgeFade;

vec3 hsvToRgb(float h, float s, float v) {
    vec3 c = vec3(h * 6.0, s, v);
    vec3 rgb = clamp(abs(mod(c.x + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
    return v * mix(vec3(1.0), rgb, s);
}

vec2 intersectBox(vec3 ro, vec3 rd, vec3 boxMin, vec3 boxMax) {
    vec3 tMin = (boxMin - ro) / rd;
    vec3 tMax = (boxMax - ro) / rd;
    vec3 t1 = min(tMin, tMax);
    vec3 t2 = max(tMin, tMax);
    return vec2(max(max(t1.x, t1.y), t1.z), min(min(t2.x, t2.y), t2.z));
}

void main(){
    vec4 nearPoint = invMVP * vec4(uv * 2.0 - 1.0, -1.0, 1.0);
    vec4 farPoint = invMVP * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    nearPoint /= nearPoint.w;
    farPoint /= farPoint.w;
    
    vec3 ro = nearPoint.xyz;
    vec3 rd = normalize(farPoint.xyz - nearPoint.xyz);
    
    vec2 t = intersectBox(ro, rd, -roomSize, roomSize);
    
    if (t.x > t.y || t.y < 0.0) { fragColor = vec4(0.05, 0.05, 0.05, 1.0); return; }
    t.x = max(t.x, 0.0);
    
    vec3 color = vec3(0.0);
    float alpha = 0.0;
    int numSteps = 120;
    float stepSize = (t.y - t.x) / float(numSteps);
    
    for (int i = 0; i < numSteps; i++) {
        vec3 pos = ro + rd * (t.x + (float(i) + 0.5) * stepSize);
        
        vec3 texCoord = (pos / roomSize) * 0.5 + 0.5;
        
        if (all(greaterThanEqual(texCoord, vec3(0.0))) && all(lessThanEqual(texCoord, vec3(1.0)))) {
            float value = texture(volumeTex, texCoord).r;
            float freqRatio = texture(freqTex, texCoord).r;
            float absVal = abs(value);
            
            if (absVal > 0.02) {
                float norm = min(absVal / amplitude, 1.0);
                
                float adjustedFreq = freqRatio;
                if (edgeFade == 1) {
                    vec3 edgeDist = min(texCoord, 1.0 - texCoord);
                    float minEdge = min(min(edgeDist.x, edgeDist.y), edgeDist.z);
                    float edgeFadeFactor = 1.0;
                    if (minEdge < 0.04) {
                        edgeFadeFactor = minEdge / 0.04;
                    }
                    adjustedFreq = mix(0.05, freqRatio, edgeFadeFactor);
                }
                
                float hue = adjustedFreq * 0.8;
                vec3 sampleColor = hsvToRgb(hue, 0.6, 0.4 + norm * 0.5);
                
                float sampleAlpha = min(0.12, absVal / amplitude * 0.25);
                color += (1.0 - alpha) * sampleAlpha * sampleColor;
                alpha += (1.0 - alpha) * sampleAlpha;
                if (alpha > 0.95) break;
            }
        }
    }
    fragColor = vec4(mix(vec3(0.05), color, alpha), 1.0);
})";
    GLuint v = glCreateShader(GL_VERTEX_SHADER); glShaderSource(v, 1, &vs, 0); glCompileShader(v);
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER); glShaderSource(f, 1, &fs, 0); glCompileShader(f);
    GLuint p = glCreateProgram(); glAttachShader(p, v); glAttachShader(p, f); glLinkProgram(p);
    glDeleteShader(v); glDeleteShader(f);
    return p;
}

// ============== INPUT ==============
void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;

    if (inputting_radius) {
        if (key == GLFW_KEY_ESCAPE) {
            inputting_radius = false;
            radius_input_buffer.clear();
            std::cout << "\nCancelled\n";
            return;
        }
        if (key == GLFW_KEY_ENTER || key == GLFW_KEY_KP_ENTER) {
            if (!radius_input_buffer.empty()) {
                std::istringstream iss(radius_input_buffer);
                float newRadius;
                if (iss >> newRadius && newRadius >= 0.01f && newRadius <= 2.0f) {
                    source_radius = newRadius;
                    std::cout << "\nSource radius: " << source_radius << "m\n";
                }
                else {
                    std::cout << "\nInvalid. Use 0.01 to 2.0 meters.\n";
                }
            }
            inputting_radius = false;
            radius_input_buffer.clear();
            return;
        }
        if (key == GLFW_KEY_BACKSPACE && !radius_input_buffer.empty()) {
            radius_input_buffer.pop_back();
            std::cout << "\rRadius (m): " << radius_input_buffer << "    " << std::flush;
            return;
        }
        if ((key >= GLFW_KEY_0 && key <= GLFW_KEY_9) || key == GLFW_KEY_PERIOD) {
            char c = (key == GLFW_KEY_PERIOD) ? '.' : ('0' + key - GLFW_KEY_0);
            if (c == '.' && radius_input_buffer.find('.') != std::string::npos) return;
            radius_input_buffer += c;
            std::cout << "\rRadius (m): " << radius_input_buffer << std::flush;
        }
        return;
    }

    if (inputting_room) {
        if (key == GLFW_KEY_ESCAPE) {
            inputting_room = false;
            room_input_buffer.clear();
            std::cout << "\nCancelled\n";
            return;
        }
        if (key == GLFW_KEY_ENTER || key == GLFW_KEY_KP_ENTER) {
            if (!room_input_buffer.empty()) {
                std::istringstream iss(room_input_buffer);
                float val;
                if (iss >> val && val >= 1.0f && val <= 500.0f) {
                    room_input_axis++;
                    if (room_input_axis < 3) {
                        if (room_input_axis == 1) ROOM_X = val / 2.0f;
                        else if (room_input_axis == 2) ROOM_Y = val / 2.0f;
                        room_input_buffer.clear();
                        const char* labels[] = { "X", "Y", "Z" };
                        std::cout << "\nEnter " << labels[room_input_axis] << " (m): " << std::flush;
                        return;
                    }
                    else {
                        setRoomDimensions(ROOM_X * 2.0f, ROOM_Y * 2.0f, val);
                        inputting_room = false;
                        room_input_buffer.clear();
                        return;
                    }
                }
                else {
                    std::cout << "\nInvalid. Use 1 to 500 meters.\n";
                }
            }
            inputting_room = false;
            room_input_buffer.clear();
            return;
        }
        if (key == GLFW_KEY_BACKSPACE && !room_input_buffer.empty()) {
            room_input_buffer.pop_back();
            const char* labels[] = { "X", "Y", "Z" };
            std::cout << "\r" << labels[room_input_axis] << " (m): " << room_input_buffer << "    " << std::flush;
            return;
        }
        if ((key >= GLFW_KEY_0 && key <= GLFW_KEY_9) || key == GLFW_KEY_PERIOD) {
            char c = (key == GLFW_KEY_PERIOD) ? '.' : ('0' + key - GLFW_KEY_0);
            if (c == '.' && room_input_buffer.find('.') != std::string::npos) return;
            room_input_buffer += c;
            const char* labels[] = { "X", "Y", "Z" };
            std::cout << "\r" << labels[room_input_axis] << " (m): " << room_input_buffer << std::flush;
        }
        return;
    }

    if (inputting_freq) {
        if (key == GLFW_KEY_ESCAPE) {
            inputting_freq = false;
            freq_input_buffer.clear();
            std::cout << "\nCancelled\n";
            return;
        }
        if (key == GLFW_KEY_ENTER || key == GLFW_KEY_KP_ENTER) {
            if (!freq_input_buffer.empty()) {
                std::istringstream iss(freq_input_buffer);
                float nf;
                if (iss >> nf && nf >= 20.0f && nf <= 20000.0f) {
                    if (input_target_key < 4) {
                        preset_frequencies_1[input_target_key] = nf;
                        std::cout << "\nKey " << (input_target_key + 1) << " = " << nf << " Hz\n";
                    }
                    else {
                        preset_frequencies_2[input_target_key - 4] = nf;
                        const char* keys[] = { "U", "I", "O", "P" };
                        std::cout << "\nKey " << keys[input_target_key - 4] << " = " << nf << " Hz\n";
                    }
                }
                else {
                    std::cout << "\nFrequency must be 20-20000 Hz\n";
                }
            }
            inputting_freq = false;
            freq_input_buffer.clear();
            return;
        }
        if (key == GLFW_KEY_BACKSPACE && !freq_input_buffer.empty()) {
            freq_input_buffer.pop_back();
            std::cout << "\rFreq (Hz): " << freq_input_buffer << "    " << std::flush;
            return;
        }
        if ((key >= GLFW_KEY_0 && key <= GLFW_KEY_9) || key == GLFW_KEY_PERIOD) {
            char c = (key == GLFW_KEY_PERIOD) ? '.' : ('0' + key - GLFW_KEY_0);
            if (c == '.' && freq_input_buffer.find('.') != std::string::npos) return;
            freq_input_buffer += c;
            std::cout << "\rFreq (Hz): " << freq_input_buffer << std::flush;
        }
        return;
    }

    if (mods & GLFW_MOD_SHIFT) {
        int target = -1;
        if (key == GLFW_KEY_1) target = 0;
        else if (key == GLFW_KEY_2) target = 1;
        else if (key == GLFW_KEY_3) target = 2;
        else if (key == GLFW_KEY_4) target = 3;
        else if (key == GLFW_KEY_U) target = 4;
        else if (key == GLFW_KEY_I) target = 5;
        else if (key == GLFW_KEY_O) target = 6;
        else if (key == GLFW_KEY_P) target = 7;

        if (target >= 0) {
            inputting_freq = true;
            input_target_key = target;
            freq_input_buffer.clear();
            if (target < 4) {
                std::cout << "Set freq for key " << (target + 1) << " (current: " << preset_frequencies_1[target] << " Hz)\nFreq (Hz): " << std::flush;
            }
            else {
                const char* keys[] = { "U", "I", "O", "P" };
                std::cout << "Set freq for key " << keys[target - 4] << " (current: " << preset_frequencies_2[target - 4] << " Hz)\nFreq (Hz): " << std::flush;
            }
            return;
        }
    }

    switch (key) {
    case GLFW_KEY_1: addWaveSource(preset_frequencies_1[0], 1); break;
    case GLFW_KEY_2: addWaveSource(preset_frequencies_1[1], 1); break;
    case GLFW_KEY_3: addWaveSource(preset_frequencies_1[2], 1); break;
    case GLFW_KEY_4: addWaveSource(preset_frequencies_1[3], 1); break;
    case GLFW_KEY_U: addWaveSource(preset_frequencies_2[0], 2); break;
    case GLFW_KEY_I: addWaveSource(preset_frequencies_2[1], 2); break;
    case GLFW_KEY_O: addWaveSource(preset_frequencies_2[2], 2); break;
    case GLFW_KEY_P: addWaveSource(preset_frequencies_2[3], 2); break;
    case GLFW_KEY_SPACE: is_running = !is_running; std::cout << (is_running ? "Running" : "Paused") << "\n"; break;
    case GLFW_KEY_R: resetSimulation(); break;
    case GLFW_KEY_C: show_cube = !show_cube; show_labels = show_cube; break;
    case GLFW_KEY_L:
        inputting_room = true;
        room_input_axis = 0;
        room_input_buffer.clear();
        std::cout << "Enter room dimensions (current: " << (ROOM_X * 2) << "x" << (ROOM_Y * 2) << "x" << (ROOM_Z * 2) << "m)\n";
        std::cout << "Enter X (m): " << std::flush;
        break;
    case GLFW_KEY_D:
        use_directivity = !use_directivity;
        std::cout << "Directivity: " << (use_directivity ? "ON" : "OFF");
        if (use_directivity) {
            std::cout << " (source radius: " << source_radius << "m)";
        }
        std::cout << "\n";
        break;
    case GLFW_KEY_S:
        speaker_mode = !speaker_mode;
        std::cout << "Speaker mode: " << (speaker_mode ? "ON (cardioid baffle)" : "OFF (point source)") << "\n";
        break;
    case GLFW_KEY_F:
        inputting_radius = true;
        radius_input_buffer.clear();
        std::cout << "Set source radius (current: " << source_radius << "m, larger=more directional)\n";
        std::cout << "Radius (m): " << std::flush;
        break;
    case GLFW_KEY_M:
        if (use_pseudo_spectral) { use_pseudo_spectral = false; use_finite_difference = true; std::cout << "Finite Difference\n"; }
        else if (use_finite_difference) { use_finite_difference = false; std::cout << "Analytical\n"; }
        else { use_pseudo_spectral = true; std::cout << "Pseudo-Spectral\n"; }
        resetSimulation();
        break;
    case GLFW_KEY_Q: amplitude = std::min(3.0f, amplitude + 0.1f); std::cout << "Amp: " << amplitude << "\n"; break;
    case GLFW_KEY_A: amplitude = std::max(0.1f, amplitude - 0.1f); std::cout << "Amp: " << amplitude << "\n"; break;
    case GLFW_KEY_V: use_volume_rendering = !use_volume_rendering; std::cout << (use_volume_rendering ? "Volume" : "Points") << "\n"; break;
    case GLFW_KEY_E:
        use_edge_fade = !use_edge_fade;
        std::cout << "Edge fade: " << (use_edge_fade ? "ON" : "OFF") << "\n";
        break;
    case GLFW_KEY_W:
        if (mods & GLFW_MOD_SHIFT) cycleWallMaterial(-1);
        else cycleWallMaterial(1);
        break;
    case GLFW_KEY_H: printMaterialList(); break;
    case GLFW_KEY_G:
        if (mods & GLFW_MOD_SHIFT) setGridSize(current_grid_preset - 1);
        else setGridSize(current_grid_preset + 1);
        break;
    case GLFW_KEY_B:
        if (mods & GLFW_MOD_SHIFT) {
            reflection_order = std::max(1, reflection_order - 1);
        }
        else {
            reflection_order = std::min(5, reflection_order + 1);
        }
        std::cout << "Reflection order: " << reflection_order << "\n";
        break;
    case GLFW_KEY_COMMA: time_scale = std::max(0.01f, time_scale * 0.8f); std::cout << "Speed: " << time_scale << "x\n"; break;
    case GLFW_KEY_PERIOD: time_scale = std::min(1.0f, time_scale * 1.25f); std::cout << "Speed: " << time_scale << "x\n"; break;
    case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(window, GLFW_TRUE); break;
    }
}

// ============== MAIN ==============
int main() {
    if (!glfwInit()) return -1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(g_windowWidth, g_windowHeight, "Wave Sim - Rectangular Room + Directivity", nullptr, nullptr);
    if (!window) { glfwTerminate(); return -1; }

    glfwMakeContextCurrent(window);
    glfwSetKeyCallback(window, keyCallback);
    glfwSetFramebufferSizeCallback(window, framebufferSizeCallback);
    glfwSwapInterval(1);

    glewExperimental = GL_TRUE;
    glewInit();

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_PROGRAM_POINT_SIZE);

    GLuint pointShader = createPointShader();
    GLuint lineShader = createLineShader();
    GLuint volumeShader = createVolumeShader();

    glGenTextures(1, &volumeTexture);
    glGenTextures(1, &freqTexture);

    float quadVerts[] = { -1,-1, 1,-1, -1,1, 1,1 };
    GLuint quadVAO, quadVBO;
    glGenVertexArrays(1, &quadVAO); glGenBuffers(1, &quadVBO);
    glBindVertexArray(quadVAO);
    glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quadVerts), quadVerts, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    GLuint cubeVAO, cubeVBO;
    glGenVertexArrays(1, &cubeVAO); glGenBuffers(1, &cubeVBO);

    GLuint pointVAO, pointVBO;
    glGenVertexArrays(1, &pointVAO); glGenBuffers(1, &pointVBO);

    GLuint labelVAO, labelVBO;
    glGenVertexArrays(1, &labelVAO); glGenBuffers(1, &labelVBO);

    updateGridSpacing();
    allocateGrids();
    initializeFFTW();
    updateSourcePositions();

    std::cout << "=== Acoustic Wave Simulator ===\n";
    std::cout << "Colors: Red=Low freq -> Purple=High\n";
    std::cout << "Source 1: 1-4 | Source 2: U,I,O,P\n";
    std::cout << "Shift+key: Set custom frequency\n";
    std::cout << "L: Set room X,Y,Z dimensions\n";
    std::cout << "D: Toggle directivity | F: Source radius\n";
    std::cout << "S: Speaker mode (cardioid baffle)\n";
    std::cout << "W/Shift+W: Wall materials | H: List\n";
    std::cout << "G/Shift+G: Grid | B/Shift+B: Reflections\n";
    std::cout << "V: volume | E: edge fade | M: method\n";
    std::cout << "</>: speed | Q/A: amp | C: cube | R: reset\n";
    std::cout << "================================\n";
    float ref_1k = 1.0f - MATERIALS[current_material].absorption[3];
    std::cout << "Wall: " << MATERIALS[current_material].name
        << " (" << (int)(ref_1k * 100) << "% @ 1kHz)\n";
    std::cout << "Room: " << (ROOM_X * 2.0f) << "m x " << (ROOM_Y * 2.0f) << "m x " << (ROOM_Z * 2.0f) << "m\n";
    std::cout << "Directivity: " << (use_directivity ? "ON" : "OFF") << " (radius: " << source_radius << "m)\n";
    std::cout << "Speaker mode: " << (speaker_mode ? "ON (cardioid)" : "OFF") << "\n";
    std::cout << "Edge fade: " << (use_edge_fade ? "ON" : "OFF") << "\n";

    double lastTime = glfwGetTime();

    while (!glfwWindowShouldClose(window)) {
        double now = glfwGetTime();
        if (g_needsTimeReset) { lastTime = now; g_needsTimeReset = false; }

        float dt = std::min((float)(now - lastTime), 0.1f);
        lastTime = now;
        float sim_dt = dt * time_scale;

        if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) rotX -= 2.0f;
        if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) rotX += 2.0f;
        if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) rotY -= 2.0f;
        if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) rotY += 2.0f;
        if (glfwGetKey(window, GLFW_KEY_EQUAL) == GLFW_PRESS) zoom = std::max(15.0f, zoom - 0.5f);
        if (glfwGetKey(window, GLFW_KEY_MINUS) == GLFW_PRESS) zoom = std::min(150.0f, zoom + 0.5f);

        updateWaves(sim_dt);

        std::vector<float> points;
        for (int i = 0; i < GRID_SIZE; i++) {
            for (int j = 0; j < GRID_SIZE; j++) {
                for (int k = 0; k < GRID_SIZE; k++) {
                    float value = waveAt(i, j, k);
                    if (std::abs(value) > 0.03f) {
                        float x = gridToWorldX((float)i);
                        float y = gridToWorldY((float)j);
                        float z = gridToWorldZ((float)k);

                        float norm = std::min(1.0f, std::abs(value) / amplitude);
                        float freqRatio = freqAt(i, j, k);

                        float hue = freqRatio * 0.8f;
                        float r, g, b;
                        hsvToRgb(hue, 0.65f, 0.4f + norm * 0.55f, r, g, b);

                        float alpha = std::min(0.85f, std::abs(value) / amplitude + 0.15f);
                        points.insert(points.end(), { x, y, z, r, g, b, alpha });
                    }
                }
            }
        }

        float x1 = gridToWorldX(source1_x);
        float y1 = gridToWorldY(source1_y);
        float z1 = gridToWorldZ(source1_z);
        points.insert(points.end(), { x1, y1, z1, 1.0f, 1.0f, 1.0f, 1.0f });

        float x2 = gridToWorldX(source2_x);
        float y2 = gridToWorldY(source2_y);
        float z2 = gridToWorldZ(source2_z);
        points.insert(points.end(), { x2, y2, z2, 1.0f, 1.0f, 1.0f, 1.0f });

        glClearColor(0.05f, 0.05f, 0.05f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        float aspect = (float)g_windowWidth / (float)g_windowHeight;
        glm::mat4 proj = glm::perspective(glm::radians(45.0f), aspect, 0.1f, 500.0f);
        glm::mat4 view = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.5f, -zoom));
        glm::mat4 model = glm::rotate(glm::mat4(1.0f), glm::radians(rotX), glm::vec3(1, 0, 0));
        model = glm::rotate(model, glm::radians(rotY), glm::vec3(0, 1, 0));
        glm::mat4 mvp = proj * view * model;

        if (use_volume_rendering) {
            if (g_texturesNeedResize || g_lastTextureSize != GRID_SIZE) {
                glBindTexture(GL_TEXTURE_3D, volumeTexture);
                glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
                glTexImage3D(GL_TEXTURE_3D, 0, GL_R32F, GRID_SIZE, GRID_SIZE, GRID_SIZE, 0, GL_RED, GL_FLOAT, nullptr);

                glBindTexture(GL_TEXTURE_3D, freqTexture);
                glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
                glTexImage3D(GL_TEXTURE_3D, 0, GL_R32F, GRID_SIZE, GRID_SIZE, GRID_SIZE, 0, GL_RED, GL_FLOAT, nullptr);

                g_texturesNeedResize = false;
                g_lastTextureSize = GRID_SIZE;
            }

            glBindTexture(GL_TEXTURE_3D, volumeTexture);
            glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, GRID_SIZE, GRID_SIZE, GRID_SIZE, GL_RED, GL_FLOAT, wave_grid);

            glBindTexture(GL_TEXTURE_3D, freqTexture);
            glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, GRID_SIZE, GRID_SIZE, GRID_SIZE, GL_RED, GL_FLOAT, freq_grid);

            glDisable(GL_DEPTH_TEST);
            glUseProgram(volumeShader);
            glUniformMatrix4fv(glGetUniformLocation(volumeShader, "invMVP"), 1, GL_FALSE, glm::value_ptr(glm::inverse(mvp)));
            glUniform3f(glGetUniformLocation(volumeShader, "roomSize"), ROOM_X, ROOM_Y, ROOM_Z);
            glUniform1f(glGetUniformLocation(volumeShader, "amplitude"), amplitude);
            glUniform1i(glGetUniformLocation(volumeShader, "edgeFade"), use_edge_fade ? 1 : 0);

            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_3D, volumeTexture);
            glUniform1i(glGetUniformLocation(volumeShader, "volumeTex"), 0);

            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_3D, freqTexture);
            glUniform1i(glGetUniformLocation(volumeShader, "freqTex"), 1);

            glBindVertexArray(quadVAO);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            glEnable(GL_DEPTH_TEST);
        }

        if (show_cube) {
            float rx = ROOM_X, ry = ROOM_Y, rz = ROOM_Z;
            float cubeVerts[] = {
                -rx,-ry,-rz, rx,-ry,-rz, rx,-ry,-rz, rx,ry,-rz,
                rx,ry,-rz, -rx,ry,-rz, -rx,ry,-rz, -rx,-ry,-rz,
                -rx,-ry,rz, rx,-ry,rz, rx,-ry,rz, rx,ry,rz,
                rx,ry,rz, -rx,ry,rz, -rx,ry,rz, -rx,-ry,rz,
                -rx,-ry,-rz, -rx,-ry,rz, rx,-ry,-rz, rx,-ry,rz,
                rx,ry,-rz, rx,ry,rz, -rx,ry,-rz, -rx,ry,rz,
            };
            glBindVertexArray(cubeVAO);
            glBindBuffer(GL_ARRAY_BUFFER, cubeVBO);
            glBufferData(GL_ARRAY_BUFFER, sizeof(cubeVerts), cubeVerts, GL_DYNAMIC_DRAW);
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);
            glEnableVertexAttribArray(0);

            glUseProgram(lineShader);
            glUniformMatrix4fv(glGetUniformLocation(lineShader, "mvp"), 1, GL_FALSE, glm::value_ptr(mvp));
            glUniform4f(glGetUniformLocation(lineShader, "col"), 0.5f, 0.5f, 0.5f, use_volume_rendering ? 0.3f : 0.2f);
            glDrawArrays(GL_LINES, 0, 24);
        }

        if (!use_volume_rendering && !points.empty()) {
            glBindVertexArray(pointVAO);
            glBindBuffer(GL_ARRAY_BUFFER, pointVBO);
            glBufferData(GL_ARRAY_BUFFER, points.size() * sizeof(float), points.data(), GL_DYNAMIC_DRAW);
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 7 * sizeof(float), 0);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 7 * sizeof(float), (void*)(3 * sizeof(float)));
            glEnableVertexAttribArray(1);

            glUseProgram(pointShader);
            glUniformMatrix4fv(glGetUniformLocation(pointShader, "mvp"), 1, GL_FALSE, glm::value_ptr(mvp));
            glDrawArrays(GL_POINTS, 0, (GLsizei)(points.size() / 7));
        }

        if (show_labels) {
            std::vector<float> labelVerts;
            float totalSizeX = ROOM_X * 2.0f;
            float labelSize = std::max(0.3f, std::max({ ROOM_X, ROOM_Y, ROOM_Z }) * 0.06f);
            float tickLen = labelSize * 0.8f;
            float labelOffset = labelSize * 2.5f;

            float tickSpacing;
            if (totalSizeX <= 5.0f) tickSpacing = 1.0f;
            else if (totalSizeX <= 20.0f) tickSpacing = 5.0f;
            else if (totalSizeX <= 50.0f) tickSpacing = 10.0f;
            else if (totalSizeX <= 200.0f) tickSpacing = 25.0f;
            else tickSpacing = 50.0f;

            for (float m = 0; m <= totalSizeX + 0.01f; m += tickSpacing) {
                float xpos = -ROOM_X + m;
                labelVerts.insert(labelVerts.end(), { xpos, -ROOM_Y, ROOM_Z, xpos, -ROOM_Y - tickLen, ROOM_Z });

                std::ostringstream oss;
                if (m == (int)m) oss << (int)m << "m";
                else oss << std::fixed << std::setprecision(1) << m << "m";
                std::string label = oss.str();

                float labelX = xpos - labelSize * 0.3f * label.length() * 0.5f;
                addTextLines(labelVerts, labelX, -ROOM_Y - labelOffset, ROOM_Z, labelSize, label);
            }

            if (!labelVerts.empty()) {
                glBindVertexArray(labelVAO);
                glBindBuffer(GL_ARRAY_BUFFER, labelVBO);
                glBufferData(GL_ARRAY_BUFFER, labelVerts.size() * sizeof(float), labelVerts.data(), GL_DYNAMIC_DRAW);
                glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);
                glEnableVertexAttribArray(0);

                glUseProgram(lineShader);
                glUniformMatrix4fv(glGetUniformLocation(lineShader, "mvp"), 1, GL_FALSE, glm::value_ptr(mvp));
                glUniform4f(glGetUniformLocation(lineShader, "col"), 0.7f, 0.7f, 0.7f, 0.8f);
                glDrawArrays(GL_LINES, 0, (GLsizei)(labelVerts.size() / 3));
            }
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    freeGrids();
    cleanupFFTW();
    glDeleteVertexArrays(1, &cubeVAO); glDeleteBuffers(1, &cubeVBO);
    glDeleteVertexArrays(1, &pointVAO); glDeleteBuffers(1, &pointVBO);
    glDeleteVertexArrays(1, &labelVAO); glDeleteBuffers(1, &labelVBO);
    glDeleteVertexArrays(1, &quadVAO); glDeleteBuffers(1, &quadVBO);
    glDeleteTextures(1, &volumeTexture);
    glDeleteTextures(1, &freqTexture);
    glDeleteProgram(pointShader);
    glDeleteProgram(lineShader);
    glDeleteProgram(volumeShader);
    glfwTerminate();
    return 0;
}